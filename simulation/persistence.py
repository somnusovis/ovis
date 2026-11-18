"""实验持久化登记层（Stage 1）。

## 职责边界（严格）

`ExperimentStore` **只做登记**：

```
experiment_id
experiment root
manifest
resolved config 的落盘
路径解析
实验存在性检查
实验注册
```

**不做**（全部由现有 `SimulationEngine` 负责，禁止第二套）：

```
event / metrics / life_trace 写入
snapshot 写入
restore
Brain decision
organism 修改
environment rule
```

> **Stage 1 唯一的运行数据写盘与 snapshot/restore 权威是 `SimulationEngine`。**
> 本模块刻意不与它竞争 —— 它只回答「这个实验的目录在哪、它是什么实验」。

## 为什么要有它

Stage 0 之前，实验产物散落在 `runs/<名字>/`，靠目录名自证身份。
本层把「一次实验」变成一个**有 id、有归属、有 manifest** 的实体：

```
runs/experiments/e001/
    manifest.json          ← 我到底是什么实验
    config/resolved.yaml   ← 跑的时候配置解析成什么样
    events.jsonl           ← 以下四个由 SimulationEngine 写
    population.jsonl
    metrics.jsonl
    life_trace.jsonl
    snapshot/
```

★ 与「实验身份必须成为协议的一部分」一致：**manifest 回答「我跑的是什么」**。

## 不静默

- 目录已存在且 `exist_ok=False` → 抛 `ExperimentExistsError`
- `manifest.json` 缺失 / 不可解析 → 抛 `ExperimentNotFoundError`
- 想打开的实验目录不存在 → 抛 `ExperimentNotFoundError`

绝不「猜一个默认实验」或「静默新建」。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

DEFAULT_EXPERIMENTS_ROOT = Path("runs/experiments")

#: 实验 id 形态：`e` + 数字（`e000` / `e001` / …）。
EXPERIMENT_ID_PATTERN = re.compile(r"^e\d{3,}$")

#: manifest 的 schema 版本。与契约的 `schema_version` 是**两个**东西：
#: 契约版本描述「实验必须具备什么」，这里是「manifest 文件本身怎么读」。
MANIFEST_SCHEMA_VERSION = 1

#: ★ Stage 4.0：**观察语义**的合法取值。
#:
#: 这是 `runs/stage4.0-shared-brain-contract.md` 的直接落地 ——
#: Stage 4 冻结了 `World(T)` 同步观察语义（Rule 1），于是「一个 tick 内
#: 所有 organism 的 observation 来自哪一份世界」**必须写进 manifest**。
#:
#: ```
#: synchronous               → 一个 tick 内全部 observe 先做完，再统一 commit
#:                             （Stage 4 起唯一正确语义；Rule 1）
#: legacy-serial-interleaved → 逐个 observe → decide → commit，后位看得到前位的消耗
#:                             （Stage 1/2 行为；**已知违反 Rule 1**）
#: ```
#:
#: ★ **为什么必须显式记录**：`e001` 时代 manifest 里**没有这个字段**，
#: "e001 是串行语义"只能靠 `EngineConfig.batch_brain` 默认 `False` 未被改来**推断** ——
#: 这不是写下来的事实。Stage 4 起，**语义是实验身份的一部分，必须落在 manifest 上**。
#: `None` = 该实验创建于 Stage 4 之前且未补标（老 manifest 兼容），**不是**"默认同步"。
OBSERVATION_SEMANTICS_SYNCHRONOUS = "synchronous"
OBSERVATION_SEMANTICS_LEGACY_SERIAL = "legacy-serial-interleaved"
OBSERVATION_SEMANTICS_VALUES = frozenset({
    OBSERVATION_SEMANTICS_SYNCHRONOUS,
    OBSERVATION_SEMANTICS_LEGACY_SERIAL,
})

#: ★ Stage 4.0：**执行实现选择器**的合法取值。
#:
#: ⚠️ **它不是实验因子。** 两个取值被 `serial≡batch` 等价测试要求**语义等价**；
#: 不等价就意味着 bug，而不是"两种实验条件"。任何拿它当自变量做消融的旧实验，
#: 结论都要重新审视（见契约 §6 问题 3 的裁定）。
#:
#: 名字保留 `batch_brain`（改名是 breaking change），但语义已从
#: "可选批量优化" 变成 "execution implementation selector"。
EXECUTION_MODE_SERIAL = "serial"
EXECUTION_MODE_BATCH = "batch"
EXECUTION_MODE_VALUES = frozenset({EXECUTION_MODE_SERIAL, EXECUTION_MODE_BATCH})


class ExperimentError(RuntimeError):
    """实验登记层错误基类。"""


class ExperimentExistsError(ExperimentError):
    """实验目录已存在（且调用方不打算复用）。"""


class ExperimentNotFoundError(ExperimentError):
    """实验目录 / manifest 不存在或不可用。**不静默新建。**"""


def _utc_now_iso() -> str:
    """墙上时钟 —— **只允许进 manifest metadata，绝不进 world state 指纹**。

    契约 §14 明确：时间戳若影响确定性比较就是错的。所以这里只写进
    manifest 的 `created_at`，不参与任何 state / fingerprint 计算。
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class ExperimentManifest:
    """`runs/experiments/<id>/manifest.json` 的只读视图。

    ★ `created_at` 是墙上时钟：**只在这里存在**，不进 world state。
    """

    experiment_id: str
    schema_version: int
    contract_version: int
    created_at: str
    seed: int
    snapshot_every: int
    brain_mode: str
    scenario: str | None = None
    ticks_planned: int | None = None
    # Stage 2：population 必须**顶层可见**，不能只藏在 resolved_config 里。
    # 理由：`population=4` 与 `population=1` 是两个不同的实验，
    # 报告里读 manifest 就该一眼看到，而不是去解 16KB 的 resolved.yaml。
    # `None` = 该实验创建于 Stage 2 之前（老 manifest 兼容），
    # **不是** "population=0"。
    population: int | None = None
    # ★ Stage 4.0：**观察语义**。见模块顶部 `OBSERVATION_SEMANTICS_*` 的说明。
    # `None` = Stage 4 之前创建且未补标的老实验（**不是**"默认同步"）。
    observation_semantics: str | None = None
    # ★ Stage 4.0：**执行实现选择器**（非实验因子）。取值 `serial` / `batch`。
    # `None` = 老实验未记（`e001` 就是靠 `EngineConfig.batch_brain` 默认值推断的）。
    execution_mode: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "experiment_id": self.experiment_id,
            "schema_version": self.schema_version,
            "contract_version": self.contract_version,
            "created_at": self.created_at,
            "seed": self.seed,
            "snapshot_every": self.snapshot_every,
            "brain_mode": self.brain_mode,
        }
        if self.population is not None:
            out["population"] = self.population
        if self.scenario is not None:
            out["scenario"] = self.scenario
        if self.ticks_planned is not None:
            out["ticks_planned"] = self.ticks_planned
        # Stage 4.0：只在**有值**时写。老实验（None）不凭空补字段 ——
        # "没记" 与 "记了同步" 是两件事，静默填默认正是本项目要消灭的那类失败。
        if self.observation_semantics is not None:
            out["observation_semantics"] = self.observation_semantics
        if self.execution_mode is not None:
            out["execution_mode"] = self.execution_mode
        out.update(dict(self.extra))
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ExperimentManifest":
        try:
            known = {
                "experiment_id", "schema_version", "contract_version",
                "created_at", "seed", "snapshot_every", "brain_mode",
                "scenario", "ticks_planned", "population",
                "observation_semantics", "execution_mode",
            }
            return cls(
                experiment_id=str(d["experiment_id"]),
                schema_version=int(d["schema_version"]),
                contract_version=int(d["contract_version"]),
                created_at=str(d["created_at"]),
                seed=int(d["seed"]),
                snapshot_every=int(d["snapshot_every"]),
                brain_mode=str(d["brain_mode"]),
                scenario=None if d.get("scenario") is None else str(d["scenario"]),
                ticks_planned=None if d.get("ticks_planned") is None else int(d["ticks_planned"]),
                # 老 manifest（Stage 1 及以前）没有这个键 → None，
                # **不是 0**。语义差别很重要：None = 当时没记，0 = 真的无生物。
                population=None if d.get("population") is None else int(d["population"]),
                # Stage 4.0：同样是"没记 → None"，**不填默认值**。
                observation_semantics=(None if d.get("observation_semantics") is None
                                       else str(d["observation_semantics"])),
                execution_mode=(None if d.get("execution_mode") is None
                                else str(d["execution_mode"])),
                extra={k: v for k, v in d.items() if k not in known},
            )
        except KeyError as exc:
            raise ExperimentNotFoundError(f"manifest 缺必需字段：{exc}") from exc


def _validate_experiment_id(experiment_id: str) -> None:
    if not EXPERIMENT_ID_PATTERN.match(experiment_id):
        raise ExperimentError(
            f"实验 id 形态非法：{experiment_id!r}；期望 'e' + 至少 3 位数字（如 e001）")


class ExperimentStore:
    """实验目录的登记簿。**只登记，不写世界数据。**"""

    def __init__(self, root: str | Path = DEFAULT_EXPERIMENTS_ROOT):
        self.root = Path(root)

    # ------------------------------------------------------------ 路径
    def experiment_dir(self, experiment_id: str) -> Path:
        _validate_experiment_id(experiment_id)
        return self.root / experiment_id

    def manifest_path(self, experiment_id: str) -> Path:
        return self.experiment_dir(experiment_id) / "manifest.json"

    def config_path(self, experiment_id: str) -> Path:
        return self.experiment_dir(experiment_id) / "config" / "resolved.yaml"

    # ------------------------------------------------------------ 存在性
    def exists(self, experiment_id: str) -> bool:
        return self.manifest_path(experiment_id).is_file()

    def list_experiments(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir()
                      if p.is_dir() and EXPERIMENT_ID_PATTERN.match(p.name)
                      and (p / "manifest.json").is_file())

    def next_experiment_id(self) -> str:
        """下一个可用 id（`e001` 起）。只读推算，不创建目录。"""
        used = {int(e[1:]) for e in self.list_experiments()}
        n = 1
        while n in used:
            n += 1
        return f"e{n:03d}"

    # ------------------------------------------------------------ 注册
    def register(self, experiment_id: str, *, seed: int,
                 snapshot_every: int, brain_mode: str,
                 contract_version: int,
                 scenario: str | None = None,
                 ticks_planned: int | None = None,
                 population: int | None = None,
                 observation_semantics: str | None = None,
                 execution_mode: str | None = None,
                 resolved_config: Mapping[str, Any] | None = None,
                 exist_ok: bool = False) -> ExperimentManifest:
        """登记一个实验：建目录 + 写 manifest + 落 resolved config。

        **不启动任何世界**。启动由调用方交给 `SimulationEngine`。

        `exist_ok=False`（默认）时目录已存在 → `ExperimentExistsError`。
        这是刻意的：Stage 1 要能区分「新实验」与「续跑已有实验」，
        静默复用目录会让两次不同实验混进同一份产物。

        ## Stage 4.0：`observation_semantics` / `execution_mode` 允许为 None

        构造**新实验**时应显式传入（`WorldSession.create()` 会传）。
        这里**不填默认值** —— 静默填 `"synchronous"` 会让老代码建出的实验
        看起来"记了语义"，而实际那只是默认值。宁可写 `None`（= 没记）。
        但**传了非法值就抛**，不静默丢弃（与 `brain_mode` 同一纪律）。
        """
        d = self.experiment_dir(experiment_id)
        if d.exists() and not exist_ok:
            raise ExperimentExistsError(
                f"实验目录已存在：{d}。要续跑请用 open()；"
                f"要新实验请换 id（下一个可用：{self.next_experiment_id()}）")

        if brain_mode not in ("rule", "shared_brain"):
            raise ExperimentError(
                f"brain_mode 必须是 'rule' 或 'shared_brain'，收到 {brain_mode!r}")

        # Stage 4.0：非法语义值**响亮地抛**，不静默降级成默认。
        if (observation_semantics is not None
                and observation_semantics not in OBSERVATION_SEMANTICS_VALUES):
            raise ExperimentError(
                f"observation_semantics 非法：{observation_semantics!r}；"
                f"合法取值 {sorted(OBSERVATION_SEMANTICS_VALUES)}")
        if execution_mode is not None and execution_mode not in EXECUTION_MODE_VALUES:
            raise ExperimentError(
                f"execution_mode 非法：{execution_mode!r}；"
                f"合法取值 {sorted(EXECUTION_MODE_VALUES)}")

        (d / "config").mkdir(parents=True, exist_ok=True)
        (d / "snapshot").mkdir(parents=True, exist_ok=True)

        if population is not None and int(population) < 0:
            raise ExperimentError(
                f"population 不能为负：{population}（0 = 无生物世界，是合法值）")

        manifest = ExperimentManifest(
            experiment_id=experiment_id,
            schema_version=MANIFEST_SCHEMA_VERSION,
            contract_version=int(contract_version),
            created_at=_utc_now_iso(),
            seed=int(seed),
            snapshot_every=int(snapshot_every),
            brain_mode=str(brain_mode),
            scenario=scenario,
            ticks_planned=ticks_planned,
            population=None if population is None else int(population),
            observation_semantics=observation_semantics,
            execution_mode=execution_mode,
        )
        self.manifest_path(experiment_id).write_text(
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")

        if resolved_config is not None:
            import yaml
            self.config_path(experiment_id).write_text(
                yaml.safe_dump(dict(resolved_config), allow_unicode=True,
                               sort_keys=False),
                encoding="utf-8")

        return manifest

    def open(self, experiment_id: str) -> ExperimentManifest:
        """打开已有实验。目录 / manifest 缺失 → `ExperimentNotFoundError`。"""
        mp = self.manifest_path(experiment_id)
        if not mp.is_file():
            raise ExperimentNotFoundError(
                f"实验不存在或未登记：{experiment_id!r}（找不到 {mp}）")
        try:
            raw = json.loads(mp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ExperimentNotFoundError(
                f"manifest 不可解析：{mp}: {exc}") from exc
        return ExperimentManifest.from_dict(raw)

    def out_dir(self, experiment_id: str) -> Path:
        """交给 `SimulationEngine(out_dir=...)` 的目录 —— **写盘权威仍是引擎**。"""
        if not self.exists(experiment_id):
            raise ExperimentNotFoundError(f"实验未登记：{experiment_id!r}")
        return self.experiment_dir(experiment_id)


__all__ = [
    "DEFAULT_EXPERIMENTS_ROOT",
    "EXPERIMENT_ID_PATTERN",
    "ExperimentError",
    "ExperimentExistsError",
    "ExperimentManifest",
    "ExperimentNotFoundError",
    "ExperimentStore",
    "MANIFEST_SCHEMA_VERSION",
    # Stage 4.0：观察语义 / 执行实现选择器的合法取值
    "OBSERVATION_SEMANTICS_SYNCHRONOUS",
    "OBSERVATION_SEMANTICS_LEGACY_SERIAL",
    "OBSERVATION_SEMANTICS_VALUES",
    "EXECUTION_MODE_SERIAL",
    "EXECUTION_MODE_BATCH",
    "EXECUTION_MODE_VALUES",
]
