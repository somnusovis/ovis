"""Phase 4-B ③-2 —— 多场景数据集生成器的源码级测试锁。

对应规格：用户裁定「**压力场景是训练分布扩展，不是修改 Action 空间**」。

```
natural             默认世界
pressure_low_food   初始食物少
pressure_depleting  中途资源耗尽（只能吃存量）
```

## 这一组要钉住的三件事

```
① 场景**只能**覆盖世界的资源参数 —— 不许碰规则开关（尤其 abundance_feedback）、
   不许碰 Action 空间、不许碰 seed/population 之外的生命参数。
② `natural` 场景对 `env_kwargs` 是**严格 no-op**，且行 schema **不含 scenario 字段** ——
   这两条合起来保证"重生成 natural 逐字节不变"，即 ③-1 的基线证据链不会断。
③ seed 在跨场景/跨 split 上**唯一** —— 重叠会让"哪个场景产出的"失去唯一性。
```

⚠️ 为什么 `natural` 的字节不变要写成测试：它是 ③-1 的**唯一**证据。
一旦有人"顺手"把 `scenario` 写进样本行，`natural` 的 sha256 就变了，
而失败是**静默**的 —— 训练照样跑，只是基线对比失去意义。所以要钉死。
"""

from __future__ import annotations

import dataclasses as dc
import json
from pathlib import Path

import pytest

from soft_environment.config import SpawnConfig

from simulation.organism_dataset import (
    ORGANISM_TOOLS,
    SCENARIOS,
    DatasetConfig,
    ScenarioRun,
    build_dataset,
    load_examples,
    parse_scenarios,
    parse_seeds,
    scenario_description,
    scenario_overrides,
)

# ---------------------------------------------------------------------------
# ① 场景注册表的边界：只许改资源参数
# ---------------------------------------------------------------------------

#: 场景**允许**覆盖的 `SoftEnvConfig` 顶层键（全部是世界资源量）。
ALLOWED_TOP_KEYS = frozenset({"initial_food", "initial_processes", "spawn"})

#: 场景**允许**覆盖的 `SpawnConfig` 字段。
#: 刻意**不含** `abundance_feedback` —— 那是规则开关（裁定 ③，默认 OFF），
#: 由场景翻转它等于"换了世界规则"，不再是分布扩展。
ALLOWED_SPAWN_KEYS = frozenset({
    "food_energy_range", "food_ttl_range", "food_spawn_interval", "food_spawn_batch",
    "proc_cpu_cost_range", "proc_mem_cost_range", "proc_lifetime_range",
    "proc_spawn_interval", "proc_spawn_batch",
})

SPAWN_DEFAULTS = {f.name: f.default for f in dc.fields(SpawnConfig)}


def test_natural_scenario_is_exactly_the_default_world() -> None:
    """`natural` 必须是空覆盖 —— 不是"差不多默认"，是空。"""
    assert SCENARIOS["natural"] == {}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenarios_only_override_world_resource_params(name: str) -> None:
    """**红线**：任何场景都不许改规则、不许改动作空间。"""
    over = scenario_overrides(name)

    unexpected = set(over) - ALLOWED_TOP_KEYS
    assert not unexpected, (
        f"场景 {name!r} 覆盖了非资源键 {sorted(unexpected)}；"
        f"场景只允许调 {sorted(ALLOWED_TOP_KEYS)}")

    if "spawn" in over:
        spawn = over["spawn"]
        changed = {f.name for f in dc.fields(type(spawn))
                   if getattr(spawn, f.name) != SPAWN_DEFAULTS[f.name]}
        assert changed <= ALLOWED_SPAWN_KEYS, (
            f"场景 {name!r} 改了 SpawnConfig 的非资源字段 {sorted(changed - ALLOWED_SPAWN_KEYS)}")
        assert "abundance_feedback" not in changed, (
            f"场景 {name!r} 翻转了 abundance_feedback —— 那是规则开关（裁定 ③），"
            f"只能由 SoftEnvConfig 的默认值决定，不许场景改")


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenarios_never_change_the_action_space(name: str) -> None:
    """动作空间是模块级常量，与场景无关 —— 场景只进 `env_kwargs`。"""
    assert ORGANISM_TOOLS == (
        "organism.search", "organism.move", "organism.eat", "organism.rest")
    assert set(scenario_overrides(name)) <= ALLOWED_TOP_KEYS


def test_scenario_overrides_returns_a_copy() -> None:
    """拿到手的 dict 必须能随便改，不许污染注册表。"""
    got = scenario_overrides("pressure_low_food")
    got["initial_food"] = 9999
    assert SCENARIOS["pressure_low_food"]["initial_food"] == 4


def test_unknown_scenario_raises_instead_of_falling_back() -> None:
    """未知场景必须响亮报错 —— 静默退回 natural 会让整批数据打错标签。"""
    with pytest.raises(KeyError, match="未知场景"):
        scenario_overrides("pressure_does_not_exist")


def test_scenario_description_is_json_safe() -> None:
    """场景描述要能直接进 meta —— 不许留 dataclass 对象。"""
    for name in SCENARIOS:
        desc = scenario_description(name)
        json.dumps(desc)  # 不抛 = JSON 安全
    assert scenario_description("pressure_low_food") == {"initial_food": 4}
    assert scenario_description("pressure_depleting")["spawn"]["food_spawn_batch"] == [0, 0]


# ---------------------------------------------------------------------------
# ② `natural` 是 no-op（基线的可复现性）
# ---------------------------------------------------------------------------

def test_natural_env_kwargs_match_the_pre_scenario_baseline() -> None:
    """`natural` 的 `env_kwargs` 必须与"没有场景机制"时逐键相同。"""
    cfg = DatasetConfig()          # scenario 默认 natural
    assert cfg.scenario == "natural"
    assert cfg.env_kwargs(7) == dict(
        seed=7, population=1, initial_food=16, initial_processes=8)


def test_scenario_overrides_land_in_env_kwargs() -> None:
    """非自然场景的覆盖必须真的进 `env_kwargs`（否则场景是装饰品）。"""
    low = DatasetConfig(scenario="pressure_low_food")
    assert low.env_kwargs(1)["initial_food"] == 4
    assert low.env_kwargs(1)["seed"] == 1        # seed 不被覆盖吃掉

    dep = DatasetConfig(scenario="pressure_depleting")
    spawn = dep.env_kwargs(1)["spawn"]
    assert spawn.food_spawn_batch == (0, 0)


def test_dataset_config_is_frozen() -> None:
    """生成参数冻结 —— 半路改它会让"同参数同文件"的声明失去意义。"""
    cfg = DatasetConfig()
    with pytest.raises(dc.FrozenInstanceError):
        cfg.ticks = 5  # type: ignore[misc]


# ---------------------------------------------------------------------------
# CLI 解析器
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec,expected", [
    ("0-7", (0, 1, 2, 3, 4, 5, 6, 7)),
    ("100,101", (100, 101)),
    ("0-3,7", (0, 1, 2, 3, 7)),
    (" 0-2 , 9 ", (0, 1, 2, 9)),
    ("5", (5,)),
    ("3-3", (3,)),
])
def test_parse_seeds(spec: str, expected: tuple[int, ...]) -> None:
    assert parse_seeds(spec) == expected


def test_parse_seeds_rejects_empty() -> None:
    for bad in ("", ",", "  "):
        with pytest.raises(ValueError):
            parse_seeds(bad)


def test_parse_scenarios_single_and_multi() -> None:
    one = parse_scenarios("natural:0-1:9")
    assert one == [ScenarioRun("natural", (0, 1), (9,))]

    many = parse_scenarios("a:0-1:9;b:2,3:10-11")
    assert many == [ScenarioRun("a", (0, 1), (9,)),
                    ScenarioRun("b", (2, 3), (10, 11))]


def test_parse_scenarios_rejects_bad_shape() -> None:
    for bad in ("natural:0-1", "a:b:c:d", "", "; "):
        with pytest.raises(ValueError):
            parse_scenarios(bad)


# ---------------------------------------------------------------------------
# ③ seed 唯一性 + 行 schema（跑真 rollout，但极小）
# ---------------------------------------------------------------------------

def test_build_dataset_rejects_duplicate_seed_across_scenarios(tmp_path: Path) -> None:
    """同一 seed 出现在两个场景 → 报错，且**在跑任何 rollout 之前**就报。"""
    runs = [ScenarioRun("natural", (0,), (1,)),
            ScenarioRun("pressure_low_food", (0,), (2,))]
    with pytest.raises(ValueError, match="seed 0 被重复使用"):
        build_dataset(tmp_path / "ds", DatasetConfig(ticks=1), runs)


def test_build_dataset_rejects_duplicate_seed_across_splits(tmp_path: Path) -> None:
    """同一 seed 同时当 train 和 valid → 直接泄漏，必须拦住。"""
    runs = [ScenarioRun("natural", (3,), (3,))]
    with pytest.raises(ValueError, match="seed 3 被重复使用"):
        build_dataset(tmp_path / "ds", DatasetConfig(ticks=1), runs)


def _tiny(out: Path) -> dict:
    """1 个 natural seed × 3 tick —— 真 rollout，只够看清 schema。"""
    return build_dataset(
        out, DatasetConfig(ticks=3, trajectory_every=1),
        [ScenarioRun("natural", (0,), (1,))])


def test_rows_do_not_carry_the_scenario(tmp_path: Path) -> None:
    """**行 schema 不含 scenario** —— 这是 `natural` 字节不变的前提。

    场景信息只进 `dataset_meta.json` 的 `runs` 表；样本行靠 seed 区间定位。
    若把 `scenario` 写进行里，重生成 `natural` 会换 sha256，③-1 基线即失效。
    """
    meta = _tiny(tmp_path / "ds")
    assert meta["splits"]["train"]["rows"] > 0

    for split in ("train", "valid"):
        for line in (tmp_path / "ds" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            assert "scenario" not in row, f"{split} 行里混进了 scenario 字段"
            assert set(row) == {"context", "episode_id", "label", "outcome",
                                "seed", "step", "tick"}


def test_run_meta_records_what_the_scenario_changed(tmp_path: Path) -> None:
    """meta 必须能回答"这个世界到底被改了什么"。"""
    meta = _tiny(tmp_path / "ds")
    assert [r["scenario"] for r in meta["runs"]] == ["natural"]
    assert meta["runs"][0]["overrides"] == {}
    assert meta["runs"][0]["train_seeds"] == [0]
    assert meta["runs"][0]["valid_seeds"] == [1]

    # per_seed 的场景标签要跟 run 一致，不能停在 cfg 的默认值
    assert {s["scenario"] for s in meta["per_seed"]} == {"natural"}


def test_per_seed_scenario_follows_the_run_not_the_cfg_default(tmp_path: Path) -> None:
    """`cfg.scenario` 是 natural 时跑 pressure 场景，per_seed 不许被误标成 natural。

    这是 `replace(cfg, scenario=run.scenario)` 的回归锁 —— 少了它，
    台账会把压力场景的 seed 记成自然场景，事后无法审计。
    """
    meta = build_dataset(
        tmp_path / "ds", DatasetConfig(ticks=3, trajectory_every=1),
        [ScenarioRun("pressure_low_food", (0,), (1,))])
    assert meta["runs"][0]["scenario"] == "pressure_low_food"
    assert meta["runs"][0]["overrides"] == {"initial_food": 4}
    assert {s["scenario"] for s in meta["per_seed"]} == {"pressure_low_food"}


def test_meta_declares_sha256_for_every_split(tmp_path: Path) -> None:
    meta = _tiny(tmp_path / "ds")
    for name in ("train.jsonl", "valid.jsonl", "rejected.jsonl"):
        assert len(meta["sha256"][name]) == 64


def test_load_examples_reads_rows_without_the_scenario_field(tmp_path: Path) -> None:
    """训练侧读入不受场景机制影响（旧数据集照样能读）。"""
    _tiny(tmp_path / "ds")
    ex = load_examples(tmp_path / "ds" / "train.jsonl")
    assert ex and all(set(e) == {"context", "label", "level", "scenario_id", "source"}
                      for e in ex)
    assert all(e["label"]["tool_id"] in ORGANISM_TOOLS for e in ex)


def test_trace_dir_is_namespaced_by_scenario(tmp_path: Path) -> None:
    """轨迹按场景分目录 —— 同名 seed 在不同场景下不许互相覆盖。"""
    build_dataset(
        tmp_path / "ds", DatasetConfig(ticks=3, trajectory_every=1),
        [ScenarioRun("natural", (0,), (1,)),
         ScenarioRun("pressure_low_food", (2,), (3,))])
    traces = tmp_path / "ds" / "_traces"
    assert (traces / "natural" / "seed0").is_dir()
    assert (traces / "pressure_low_food" / "seed2").is_dir()


# ---------------------------------------------------------------------------
# ④ run 级归因：`runs[].action_histogram` 只能包含**该 run 自己的 seed** 的行
# ---------------------------------------------------------------------------

def _rows_by_scenario(out: Path, meta: dict) -> dict[str, list[dict]]:
    """按行自带的 `seed` 归因到场景（不依赖生成器的任何中间量）。"""
    seed_to_scenario = {
        int(seed): str(run["scenario"])
        for run in meta["runs"]
        for seed in list(run["train_seeds"]) + list(run["valid_seeds"])
    }
    grouped: dict[str, list[dict]] = {}
    for split in ("train", "valid"):
        with (out / f"{split}.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                grouped.setdefault(seed_to_scenario[int(row["seed"])], []).append(row)
    return grouped


def test_run_histogram_counts_only_its_own_seeds(tmp_path: Path) -> None:
    """多 run 时 `runs[].action_histogram` 必须按 seed 归因，不能"先拼后切"。

    回归锁：生成器原先写 `run_rows = (train_rows + valid_rows)[rows_before:]`，
    这是**先拼后切** —— 第 2 个 run 起，窗口会跨过 `train_rows|valid_rows` 的拼接边界，
    把前面 run 的尾部行混进来。实测 `pressure_depleting` 报成 `move=30`（真值 57），
    且只在"按场景归因"时暴露，顶层 split 直方图完全正常，所以很难被发现。

    ⚠️ **`rows` 抓不到这个 bug**：拼接窗口的长度恰好等于该 run 自己贡献的行数
    （`(T1+T2+V1+V2)-(T1+V1) = T2+V2`），所以只有**组成**会错。
    因此这里必须比 `action_histogram`，并且要让"混进来的那批行"与"本该有的那批行"
    差异足够大 —— 所以第 1 个 run 的 **valid** 与第 2 个 run 的 **train** 各给 5 个 seed
    （单 seed 时两边可能碰巧同分布，断言就会空过）。
    """
    runs = [ScenarioRun("natural", (0,), (1, 2, 3, 4, 5)),
            ScenarioRun("pressure_low_food", (10, 11, 12, 13, 14), (15,))]
    out = tmp_path / "ds"
    meta = build_dataset(out, DatasetConfig(ticks=60, trajectory_every=1), runs)

    grouped = _rows_by_scenario(out, meta)
    assert set(grouped) == {"natural", "pressure_low_food"}

    hist_by_run = {str(r["scenario"]): r["action_histogram"] for r in meta["runs"]}
    # 前提：两个 run 的行为谱必须不同，这个测试才有牙齿
    assert hist_by_run["natural"] != hist_by_run["pressure_low_food"], (
        "两个 run 的行为直方图相同 → 本测试无法区分归因对错，请换 seed/ticks")

    for run in meta["runs"]:
        scenario = str(run["scenario"])
        mine = grouped[scenario]
        assert run["rows"] == len(mine), f"{scenario} 的 rows 与按 seed 归因的行数不符"
        expected: dict[str, int] = {}
        for row in mine:
            tid = row["label"]["tool_id"]
            expected[tid] = expected.get(tid, 0) + 1
        assert run["action_histogram"] == dict(sorted(expected.items())), (
            f"{scenario} 的 action_histogram 混进了别的 run 的行")

    # 守恒：各 run 直方图之和 == 全部行的直方图。
    # "先拼后切"会让第 1 个 run 的 valid 行被**重复计数**、第 2 个 run 的 train 行被**漏掉**。
    total: dict[str, int] = {}
    for scenario in hist_by_run:
        for tool, n in hist_by_run[scenario].items():
            total[tool] = total.get(tool, 0) + n
    recomputed: dict[str, int] = {}
    for rows in grouped.values():
        for row in rows:
            tid = row["label"]["tool_id"]
            recomputed[tid] = recomputed.get(tid, 0) + 1
    assert total == recomputed, "各 run 直方图之和 ≠ 全部行的直方图（归因重复或遗漏）"


def test_run_histogram_rejects_a_foreign_seed(tmp_path: Path) -> None:
    """行里的 seed 必须能在 meta.runs 里找到归属 —— 否则归因无从谈起。"""
    out = tmp_path / "ds"
    meta = build_dataset(out, DatasetConfig(ticks=2, trajectory_every=1),
                         [ScenarioRun("natural", (0,), (1,))])
    grouped = _rows_by_scenario(out, meta)
    assert set(grouped) == {"natural"}
    assert meta["runs"][0]["rows"] == len(grouped["natural"])
