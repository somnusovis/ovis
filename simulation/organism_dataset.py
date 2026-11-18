"""Phase 4-A：organism 决策数据集生成器（裁定 3）。

**来源 = 确定性规则教师 rollout**（`bridge.loop.survive_policy`）。
不用随机数驱动决策、不引入 evolution、不混入旧 `data_v2/` 数据。

## 产出（默认 `data/organism/`）

```
train.jsonl        监督样本：(context → 教师动作) + outcome 辅助字段
valid.jsonl        留出 seed 生成（**seed 不重叠 → 场景不重叠，防泄漏**）
rejected.jsonl     被 Validator 拒绝的决策（审计用，**不进训练**）
dataset_meta.json  生成参数 + 统计 + 文件 sha256
```

## 纪律

- **决策只用教师，不用 RNG** —— 同一 seed 重跑必得同一文件（sha256 自证）。
- **不消耗 Environment RNG**（教师是纯函数）。
- `label` 只含 `action_type / tool_id / target_id`：organism 工具的 arguments 由
  `bridge.actions.instantiate_arguments` 重建，且其键名**不在 `ARG_KEYS`** 里，
  所以 LDM 的 args 头对 organism **天然无监督** —— 这是事实，不是省略。
- **被 Validator 拒绝的决策不入训练集**（沿用 `ldm/training/dataset/dataset.py`
  的既有过滤哲学：那是环境问题，不是要模仿的行为）。

## 场景（Phase 4-B ③-2）

用户裁定：**压力场景是"训练分布扩展"，不是"修改 Action 空间"**。
所以场景**只调世界的资源参数**（`initial_food` / `SpawnConfig`），
`SoftEnvironment → Observation → survive_policy → real Action` 这条链**完全不变**，
4 个工具永远是 `search / move / eat / rest`。

```
natural             默认世界（initial_food=16 + 默认 SpawnConfig）
pressure_low_food   初始食物少（initial_food=4）—— 提高"本地不可持续"的出现频率
pressure_depleting  中途资源耗尽（food_spawn_batch=(0,0)，只能吃存量）
```

⚠️ **行 schema 不随场景变化** —— 场景信息只进 `dataset_meta.json` 的 `runs` 表。
理由：`natural` 是本轮 ③-1 的基线证据，**必须保持字节不变**；
若把 `scenario` 写进行里，重生成 `natural` 就会换 sha256，基线证据链断掉。
场景与 seed 区间一一对应（见 meta），seed 本身即足够定位。

## 用法

```bash
# 单场景（兼容旧用法）
python -m simulation.organism_dataset --out data/organism/natural \
    --scenario natural --train-seeds 0-7 --valid-seeds 100-101

# 多场景合并成一套（Phase 4-B ③-2 的 pressure）
python -m simulation.organism_dataset --out data/organism/pressure \
    --scenarios "pressure_low_food:1000-1029:2000-2004;pressure_depleting:1100-1119:2100-2102"
```

`--scenarios` 语法：`场景名:train_seeds:valid_seeds`，多个场景用 `;` 分隔；
seed 支持 `a-b` 区间或逗号列表。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

from soft_environment.config import SoftEnvConfig, SpawnConfig
from soft_environment.environment import SoftEnvironment

from bridge import loop as bl
from simulation.engine import EngineConfig, SimulationEngine

# Phase 3.1–3.3 定的 organism 动作空间（4 个）
ORGANISM_TOOLS: tuple[str, ...] = (
    "organism.search",
    "organism.move",
    "organism.eat",
    "organism.rest",
)

TEACHER_ID = "bridge.loop.survive_policy"

# 场景注册表：**只覆盖世界的资源参数**，不动任何规则代码、不动 Action 空间。
# `{}` = 完全默认（natural）。
SCENARIOS: dict[str, dict[str, Any]] = {
    "natural": {},
    "pressure_low_food": {"initial_food": 4},
    "pressure_depleting": {"spawn": SpawnConfig(food_spawn_batch=(0, 0))},
}


def scenario_overrides(name: str) -> dict[str, Any]:
    """场景对 `SoftEnvConfig` 的覆盖项（未知场景 → 响亮报错，不静默退回默认）。"""
    if name not in SCENARIOS:
        raise KeyError(f"未知场景 {name!r}；可选：{sorted(SCENARIOS)}")
    return dict(SCENARIOS[name])


def scenario_description(name: str) -> dict[str, Any]:
    """JSON 安全的场景描述（进 meta，供审计"这个世界到底被改了什么"）。

    ⚠️ tuple **显式转 list**：`json.dumps` 本来就把 tuple 写成数组，所以落盘内容
    不变；但读回 `dataset_meta.json` 拿到的是 list。若不转，就会出现
    "内存里的描述 `(0,0)` ≠ 落盘的描述 `[0,0]`" —— 拿 meta 做回归比对时会**假失败**。
    """
    over = scenario_overrides(name)
    desc: dict[str, Any] = {}
    if "initial_food" in over:
        desc["initial_food"] = over["initial_food"]
    if "spawn" in over:
        desc["spawn"] = {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in asdict(over["spawn"]).items()
        }
    return desc


@dataclass(frozen=True)
class DatasetConfig:
    """生成参数。全部显式，便于"同参数必得同文件"的复现声明。"""

    scenario: str = "natural"
    train_seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
    valid_seeds: tuple[int, ...] = (100, 101)
    ticks: int = 1000
    population: int = 1
    initial_food: int = 16
    initial_processes: int = 8
    max_history: int = 8
    # 只影响台账记录频率，**不影响**生物行为（3.5/3.6 已锁）
    trajectory_every: int = 25

    def env_kwargs(self, seed: int) -> dict[str, Any]:
        kwargs: dict[str, Any] = dict(seed=seed, population=self.population,
                                      initial_food=self.initial_food,
                                      initial_processes=self.initial_processes)
        kwargs.update(scenario_overrides(self.scenario))
        return kwargs


@dataclass(frozen=True)
class ScenarioRun:
    """一次场景 rollout 的 seed 分配（`--scenarios` 的一项）。"""

    scenario: str
    train_seeds: tuple[int, ...]
    valid_seeds: tuple[int, ...]


def _label_of(raw: dict[str, Any]) -> dict[str, Any]:
    """教师原始返回 → 训练标签。

    **刻意不带 `arguments`** —— 见模块 docstring。
    """
    return {
        "action_type": raw.get("action_type"),
        "tool_id": raw.get("tool_id"),
        "target_id": raw.get("target_id"),
    }


def _outcome_of(trace: dict[str, Any]) -> dict[str, Any]:
    """`runtime.trace_fields()` → outcome 辅助字段（**不进模型 target**）。"""
    result = trace.get("observation_result") or {}
    validation = trace.get("validation") or {}
    return {
        "validation_ok": bool(validation.get("ok")),
        "validation_code": validation.get("code"),
        "executed_action": trace.get("executed_action"),
        "life_behavior": trace.get("life_behavior"),
        "fallback": bool(trace.get("fallback")),
        "success": result.get("success") if isinstance(result, dict) else None,
        "energy_before": trace.get("energy_before"),
        "energy_after": trace.get("energy_after"),
        "health_before": trace.get("health_before"),
        "health_after": trace.get("health_after"),
        "action_cost": trace.get("action_cost"),
        "brain_cost": trace.get("brain_cost"),
        "alive": bool(trace.get("alive")),
        "death_cause": trace.get("death_cause"),
    }


def rollout_seed(seed: int, cfg: DatasetConfig, *,
                 trace_dir: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """跑一个 seed 的确定性教师 rollout，返回 `(逐 tick 记录, 该 seed 的 meta)`。

    每条记录 = `{"context", "label", "outcome"}` + 定位字段。
    """
    captured: list[dict[str, Any]] = []

    def teacher(context: dict[str, Any]) -> dict[str, Any]:
        raw = bl.survive_policy(context)
        # context 是每 tick 新造的 dict；deepcopy 只是防御性隔离
        captured.append({"context": copy.deepcopy(context), "label": _label_of(raw)})
        return raw

    env = SoftEnvironment.start(SoftEnvConfig(**cfg.env_kwargs(seed)))
    organism_id = next(iter(env.state.organisms))
    runtime = bl.OrganismRuntime(env=env, organism_id=organism_id,
                                 policy=teacher, max_history=cfg.max_history)
    engine = SimulationEngine(
        env,
        EngineConfig(
            # 默认落点与 `build_dataset` 的命名空间一致（`_traces/<场景>/seed<N>`）；
            # `build_dataset` 总会显式传 `trace_dir`，这里只是直接调用时的兜底。
            out_dir=Path(trace_dir or (Path("data/organism") / "_traces"
                                      / cfg.scenario / f"seed{seed}")),
            trajectory_every=cfg.trajectory_every),
    )
    engine.attach_organism(runtime)

    records: list[dict[str, Any]] = []
    for tick in range(cfg.ticks):
        before = len(captured)
        engine.step()
        if len(captured) == before:
            break                      # 生物已死，本 tick 无决策
        last = captured[-1]
        trace = runtime.trace_fields()
        if trace is None:
            break                      # 同上：无行为链投影
        records.append({
            "episode_id": f"org_s{seed}",
            "seed": seed,
            "tick": tick,
            "step": len(records),
            "context": last["context"],
            "label": last["label"],
            "outcome": _outcome_of(trace),
        })

    # 收尾状态：数值走 `state_vector()`，存活/死因走最后一行的行为链投影
    sv = bl.state_vector(runtime.record)
    last = records[-1]["outcome"] if records else {}
    records_meta = {
        "seed": seed,
        "scenario": cfg.scenario,
        "ticks_requested": cfg.ticks,
        "ticks_recorded": len(records),
        "alive_at_end": last.get("alive"),
        "death_cause": last.get("death_cause"),
        "final_energy": round(float(sv["energy"]), 4),
        "final_health": round(float(sv["health"]), 4),
        "final_stress": round(float(sv["stress"]), 4),
        "final_hunger": round(float(sv["hunger"]), 4),
        "final_posture": sv["posture"],
    }
    return records, records_meta


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _action_histogram(rows: list[dict[str, Any]]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for row in rows:
        key = str((row.get("label") or {}).get("tool_id"))
        hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items()))


def build_dataset(out_dir: str | Path = "data/organism",
                  cfg: DatasetConfig | None = None,
                  runs: list[ScenarioRun] | None = None) -> dict[str, Any]:
    """生成整套数据集，返回 meta（同时写入 `dataset_meta.json`）。

    `runs` 为 None 时退化成单场景（用 `cfg.scenario` / `cfg.train_seeds` / `cfg.valid_seeds`），
    与旧行为完全一致。
    """
    cfg = cfg or DatasetConfig()
    if runs is None:
        runs = [ScenarioRun(cfg.scenario, cfg.train_seeds, cfg.valid_seeds)]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    per_seed: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    run_meta: list[dict[str, Any]] = []

    # seed 不得跨场景/跨 split 重叠 —— 重叠会让"哪个场景产出的"失去唯一性
    seen: dict[int, str] = {}
    for run in runs:
        for split, seeds in (("train", run.train_seeds), ("valid", run.valid_seeds)):
            for seed in seeds:
                if seed in seen:
                    raise ValueError(
                        f"seed {seed} 被重复使用：{seen[seed]} 与 {run.scenario}/{split}")
                seen[seed] = f"{run.scenario}/{split}"

    for run in runs:
        run_cfg = replace(cfg, scenario=run.scenario,
                          train_seeds=run.train_seeds, valid_seeds=run.valid_seeds)
        # ⚠️ 必须**分别**记住两个 split 的长度，不能用 `len(train)+len(valid)` 记一个数：
        # `(train_rows + valid_rows)[rows_before:]` 是"先拼后切"，第 1 个 run 之后
        # 窗口会跨过拼接边界 —— 第 N 个 run 的 `run_rows` 里会混进前面 run 的尾部行。
        # 实测：`pressure_depleting` 的 14,074 行里混进了 10,860 行 low_food 的 valid 行，
        # 于是按场景归因的 move 数报成 30（真值 57）。顶层 split 直方图因为分开算，
        # 不受影响 —— 所以这个 bug 只在"按场景归因"时才暴露。
        train_before, valid_before = len(train_rows), len(valid_rows)
        for split, seeds in (("train", run.train_seeds), ("valid", run.valid_seeds)):
            for seed in seeds:
                records, meta = rollout_seed(
                    seed, run_cfg,
                    trace_dir=out / "_traces" / run.scenario / f"seed{seed}")
                per_seed.append({**meta, "split": split})
                for row in records:
                    if row["outcome"]["validation_ok"]:
                        (train_rows if split == "train" else valid_rows).append(row)
                    else:
                        rejected_rows.append(row)
        run_rows = train_rows[train_before:] + valid_rows[valid_before:]
        run_meta.append({
            "scenario": run.scenario,
            "overrides": scenario_description(run.scenario),
            "train_seeds": list(run.train_seeds),
            "valid_seeds": list(run.valid_seeds),
            "rows": len(run_rows),
            "action_histogram": _action_histogram(run_rows),
        })

    train_path = out / "train.jsonl"
    valid_path = out / "valid.jsonl"
    rejected_path = out / "rejected.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(valid_path, valid_rows)
    _write_jsonl(rejected_path, rejected_rows)

    # 教师决策树 5 个分支的可达性（数据集自带的诊断，不是猜测）
    reachable = {t: 0 for t in ORGANISM_TOOLS}
    for row in train_rows + valid_rows:
        tid = row["label"].get("tool_id")
        if tid in reachable:
            reachable[tid] += 1

    meta: dict[str, Any] = {
        "phase": "4-B",
        "teacher": TEACHER_ID,
        "config": {**asdict(cfg)},
        "runs": run_meta,
        "splits": {
            "train": {"rows": len(train_rows)},
            "valid": {"rows": len(valid_rows)},
            "rejected": {"rows": len(rejected_rows)},
        },
        "action_histogram": {
            "train": _action_histogram(train_rows),
            "valid": _action_histogram(valid_rows),
        },
        "teacher_branch_reachability": reachable,
        "unreachable_actions": sorted(t for t, n in reachable.items() if n == 0),
        "per_seed": per_seed,
        "sha256": {
            "train.jsonl": _sha256(train_path),
            "valid.jsonl": _sha256(valid_path),
            "rejected.jsonl": _sha256(rejected_path),
        },
    }
    (out / "dataset_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


# --------------------------------------------------------------------------
# 训练侧读入（供 trainer 用；不在这里 import torch / ldm）
# --------------------------------------------------------------------------
def load_examples(path: str | Path) -> list[dict[str, Any]]:
    """读 jsonl → `[{context, label, level, scenario_id, source}]`。

    刻意**不**在这里构造 `DatasetExample` —— 那会把 `ldm` 拉进 `simulation`
    的 import 图（依赖铁律：`simulation` 不导入 `ldm`）。训练脚本自己包。
    """
    out: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        out.append({
            "context": row["context"],
            "label": row["label"],
            "level": 0,
            "scenario_id": row.get("episode_id", ""),
            "source": "teacher",
        })
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_seeds(spec: str) -> tuple[int, ...]:
    """`"0-7"` / `"100,101"` / `"0-3,7"` → 元组。"""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError(f"空的 seed 规格: {spec!r}")
    return tuple(out)


def parse_scenarios(spec: str) -> list[ScenarioRun]:
    """`"name:train:valid;name:train:valid"` → `[ScenarioRun, ...]`。"""
    runs: list[ScenarioRun] = []
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(":")
        if len(parts) != 3:
            raise ValueError(f"场景规格应为 `name:train_seeds:valid_seeds`，收到 {chunk!r}")
        name, train_spec, valid_spec = (p.strip() for p in parts)
        runs.append(ScenarioRun(name, parse_seeds(train_spec), parse_seeds(valid_spec)))
    if not runs:
        raise ValueError(f"空的场景规格: {spec!r}")
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 organism 决策数据集（Phase 4-A / 4-B）")
    parser.add_argument("--out", default="data/organism")
    parser.add_argument("--ticks", type=int, default=1000)
    parser.add_argument("--trajectory-every", type=int, default=25)
    # 单场景（旧用法）
    parser.add_argument("--scenario", default="natural", choices=sorted(SCENARIOS))
    parser.add_argument("--train-seeds", default="0-7")
    parser.add_argument("--valid-seeds", default="100-101")
    # 多场景合并（Phase 4-B ③-2）
    parser.add_argument("--scenarios", default=None,
                        help="`name:train:valid;name:train:valid`；给了就忽略单场景参数")
    args = parser.parse_args(argv)

    cfg = DatasetConfig(ticks=args.ticks, trajectory_every=args.trajectory_every)
    runs = parse_scenarios(args.scenarios) if args.scenarios else [
        ScenarioRun(args.scenario, parse_seeds(args.train_seeds),
                    parse_seeds(args.valid_seeds))]
    meta = build_dataset(args.out, cfg, runs)

    print(json.dumps({k: meta[k] for k in
                      ("teacher", "runs", "splits", "action_histogram",
                       "teacher_branch_reachability", "unreachable_actions", "sha256")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
