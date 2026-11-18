"""环境配置加载：`configs/environments/*.yaml` → `EnvSpec`。

**配置不写死在 Python 里**（计划 §14 Phase 2c 硬约束）。
本模块是 YAML 与 `SoftEnvConfig` / `EngineConfig` 之间唯一的翻译层。

## 支持的 schema

```yaml
env_id: baseline              # 缺省 = 文件名
seed: 0                       # 缺省 = 由 env_id 稳定派生（保证批量实验 seed 独立）

population:
  initial: 4

resources:
  food_initial: 32
  food_max: 64
  cpu_budget: null            # 留空 = 满池成本（见 soft_environment.config.derive_budgets）
  memory_budget: null

processes:
  initial: 8
  max: 32
  enforce_budget: false       # true 才让预算真正约束生成

simulation:
  tick_interval: 0.1          # 秒 / tick，0 = 全速
  ticks: 0                    # 0 = 一直跑（直到收到停止信号）
  snapshot_every: 0
  trajectory_every: 10        # Q9：默认降采样
  heartbeat_every: 50         # 每 N tick 写一次状态心跳

logging:
  events: true
  population: true
  metrics: true
  trajectory: true

pressure:
  mode: simulated             # simulated | measured
                              # （governor 是未接线的历史遗留，会被拒绝）

measured:                     # 外生输入（Phase 4-A）：真实机器读数
  source: none                # none | record | replay
  disk_path: "."              # 采样磁盘占用的路径（VM 上给 /）
  cpu_interval_s: 1.0         # 分层采样节奏，单位是**墙钟秒**，不是 tick
  disk_interval_s: 5.0
  proc_interval_s: 2.0

brain:                        # Phase 4 才生效；现在只记录，不静默丢弃
  type: rule
  learning: false
  evolution: false
```

## 不静默吞配置

任何**没被映射**的键都会进 `EnvSpec.unmapped` 并在启动时打印出来。
宁可吵，也不要"我改了配置但它没生效"这种沉默失败。
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from simulation.engine import EngineConfig
from soft_environment.config import PressureConfig, SoftEnvConfig, SpawnConfig

# Runtime 层默认降采样倍数（Q9 裁定）。引擎自身默认是 1。
DEFAULT_TRAJECTORY_EVERY = 10
DEFAULT_HEARTBEAT_EVERY = 50


@dataclass
class EnvSpec:
    """一个环境的完整启动规格。"""

    env_id: str
    soft: SoftEnvConfig
    engine: EngineConfig
    tick_interval: float = 0.0
    ticks: int = 0                     # 0 = 一直跑
    heartbeat_every: int = DEFAULT_HEARTBEAT_EVERY
    brain: dict[str, Any] = field(default_factory=dict)
    source: Path | None = None
    unmapped: dict[str, Any] = field(default_factory=dict)

    @property
    def out_dir(self) -> Path:
        return self.engine.out_dir

    def to_dict(self) -> dict[str, Any]:
        return {
            "env_id": self.env_id,
            "seed": self.soft.seed,
            "tick_interval": self.tick_interval,
            "ticks": self.ticks,
            "heartbeat_every": self.heartbeat_every,
            "out_dir": str(self.engine.out_dir),
            "population": self.soft.population,
            "initial_food": self.soft.initial_food,
            "max_food": self.soft.max_food,
            "initial_processes": self.soft.initial_processes,
            "max_processes": self.soft.max_processes,
            "enforce_budget": self.soft.enforce_budget,
            "trajectory_every": self.engine.trajectory_every,
            "pressure_mode": self.soft.pressure.mode,
            "brain": dict(self.brain),
            "source": str(self.source) if self.source else "",
            "unmapped": dict(self.unmapped),
        }


def stable_seed(env_id: str) -> int:
    """由 env_id 稳定派生 seed。

    用途：批量实验时每个环境**自动拿到独立 seed**，不用手写 8 个数字。
    用 crc32 而不是 `hash()` —— 后者受 `PYTHONHASHSEED` 影响，不可复现。
    """
    return zlib.crc32(env_id.encode("utf-8")) & 0x7FFFFFFF


def _get(d: dict[str, Any], *path: str, default: Any = None) -> Any:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def spec_from_dict(d: dict[str, Any], env_id: str | None = None,
                   source: Path | None = None,
                   out_root: Path | None = None) -> EnvSpec:
    """把配置 dict 翻成 `EnvSpec`。未映射的键收进 `unmapped`。"""
    if not isinstance(d, dict):
        raise ValueError(f"配置根节点必须是 mapping，收到 {type(d).__name__}")

    eid = str(d.get("env_id") or env_id or (source.stem if source else "env"))
    seed = d.get("seed")
    seed = stable_seed(eid) if seed is None else int(seed)

    soft = SoftEnvConfig(
        seed=seed,
        population=int(_get(d, "population", "initial", default=1)),
        initial_food=int(_get(d, "resources", "food_initial", default=16)),
        max_food=int(_get(d, "resources", "food_max", default=128)),
        initial_processes=int(_get(d, "processes", "initial", default=8)),
        max_processes=int(_get(d, "processes", "max", default=64)),
        max_events=int(_get(d, "simulation", "max_events", default=10000)),
        cpu_budget=_get(d, "resources", "cpu_budget", default=None),
        memory_budget=_get(d, "resources", "memory_budget", default=None),
        enforce_budget=bool(_get(d, "processes", "enforce_budget", default=False)),
        # ⚠️ `pressure` / `measured_*` 必须**在构造时**给 ——
        # 事后 `soft.pressure = ...` 会绕过 `SoftEnvConfig.__post_init__`，
        # 于是"pressure=measured 但没有外生输入源"这种错配就没人拦了。
        pressure=PressureConfig(
            mode=str(_get(d, "pressure", "mode", default="simulated")),
        ),
        measured_source=str(_get(d, "measured", "source", default="none")),
        measured_disk_path=str(_get(d, "measured", "disk_path", default=".")),
        measured_cpu_interval_s=float(_get(d, "measured", "cpu_interval_s", default=1.0)),
        measured_disk_interval_s=float(_get(d, "measured", "disk_interval_s", default=5.0)),
        measured_proc_interval_s=float(_get(d, "measured", "proc_interval_s", default=2.0)),
    )
    soft.spawn = SpawnConfig(
        food_spawn_interval=int(_get(d, "simulation", "food_spawn_interval", default=5)),
        proc_spawn_interval=int(_get(d, "simulation", "proc_spawn_interval", default=10)),
    )

    out_dir = _get(d, "simulation", "out_dir", default=None)
    if out_dir is None:
        root = out_root or Path("runs/environments")
        out_dir = root / eid
    engine = EngineConfig(
        out_dir=Path(out_dir),
        snapshot_every=int(_get(d, "simulation", "snapshot_every", default=0)),
        write_events=bool(_get(d, "logging", "events", default=True)),
        write_population=bool(_get(d, "logging", "population", default=True)),
        write_metrics=bool(_get(d, "logging", "metrics", default=True)),
        write_trajectory=bool(_get(d, "logging", "trajectory", default=True)),
        trajectory_every=int(_get(d, "simulation", "trajectory_every",
                                  default=DEFAULT_TRAJECTORY_EVERY)),
    )

    spec = EnvSpec(
        env_id=eid,
        soft=soft,
        engine=engine,
        tick_interval=float(_get(d, "simulation", "tick_interval", default=0.0)),
        ticks=int(_get(d, "simulation", "ticks", default=0)),
        heartbeat_every=max(1, int(_get(d, "simulation", "heartbeat_every",
                                        default=DEFAULT_HEARTBEAT_EVERY))),
        brain=dict(_get(d, "brain", default={}) or {}),
        source=source,
        unmapped=_collect_unmapped(d),
    )
    return spec


_KNOWN_TOP = {
    "env_id", "seed", "population", "resources", "processes",
    "simulation", "logging", "pressure", "measured", "brain",
}
_KNOWN_NESTED: dict[str, set[str]] = {
    "population": {"initial"},
    "resources": {"food_initial", "food_max", "cpu_budget", "memory_budget"},
    "processes": {"initial", "max", "enforce_budget"},
    "simulation": {
        "tick_interval", "ticks", "snapshot_every", "trajectory_every",
        "heartbeat_every", "max_events", "food_spawn_interval",
        "proc_spawn_interval", "out_dir",
    },
    "logging": {"events", "population", "metrics", "trajectory"},
    "pressure": {"mode"},
    "measured": {"source", "disk_path", "cpu_interval_s", "disk_interval_s",
                 "proc_interval_s"},
}


def _collect_unmapped(d: dict[str, Any]) -> dict[str, Any]:
    """找出配置里写了但**没有被使用**的键 —— 不静默吞掉。"""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if k not in _KNOWN_TOP:
            out[k] = v
            continue
        if k == "brain" or not isinstance(v, dict):
            continue
        known = _KNOWN_NESTED.get(k, set())
        extra = {kk: vv for kk, vv in v.items() if kk not in known}
        if extra:
            out[k] = extra
    return out


def load_spec(path: Path, out_root: Path | None = None) -> EnvSpec:
    """从一个 YAML 文件加载规格。"""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return spec_from_dict(raw, env_id=path.stem, source=path, out_root=out_root)


def load_all(configs_dir: Path, out_root: Path | None = None) -> list[EnvSpec]:
    """扫描目录下所有 `*.yaml`（**自动发现**，不写死清单）。"""
    configs_dir = Path(configs_dir)
    if not configs_dir.exists():
        return []
    return [load_spec(p, out_root=out_root)
            for p in sorted(configs_dir.glob("*.yaml")) if p.is_file()]


def batch_specs(base: EnvSpec, count: int, prefix: str = "experiment",
                out_root: Path | None = None) -> list[EnvSpec]:
    """由一份基础规格派生出 N 个**独立 seed / 独立目录**的实验环境。"""
    if count < 1:
        raise ValueError("count 必须 >= 1")
    specs: list[EnvSpec] = []
    for i in range(1, count + 1):
        eid = f"{prefix}-{i:03d}"
        root = out_root or base.engine.out_dir.parent
        specs.append(EnvSpec(
            env_id=eid,
            soft=_clone_soft(base.soft, seed=stable_seed(eid)),
            engine=EngineConfig(
                out_dir=Path(root) / eid,
                snapshot_every=base.engine.snapshot_every,
                max_snapshots=base.engine.max_snapshots,
                write_events=base.engine.write_events,
                write_population=base.engine.write_population,
                write_metrics=base.engine.write_metrics,
                write_trajectory=base.engine.write_trajectory,
                trajectory_every=base.engine.trajectory_every,
            ),
            tick_interval=base.tick_interval,
            ticks=base.ticks,
            heartbeat_every=base.heartbeat_every,
            brain=dict(base.brain),
            source=base.source,
            unmapped=dict(base.unmapped),
        ))
    return specs


def _clone_soft(src: SoftEnvConfig, seed: int) -> SoftEnvConfig:
    """复制一份 SoftEnvConfig（避免批量实验共享同一个对象）。"""
    import copy

    c = copy.deepcopy(src)
    c.seed = seed
    return c


def spec_to_yaml_dict(spec: EnvSpec) -> dict[str, Any]:
    """`EnvSpec` → 可直接 `yaml.safe_dump` 的 dict。

    用途：launcher 把**实际启动的规格**落盘到 `runs/runtime/specs/<env>.yaml`。
    这样"我到底启动了什么"有文件留证，而不是只存在于当时的命令行里。
    与 `spec_from_dict` 构成往返（round-trip），有测试锁住。
    """
    return {
        "env_id": spec.env_id,
        "seed": spec.soft.seed,
        "population": {"initial": spec.soft.population},
        "resources": {
            "food_initial": spec.soft.initial_food,
            "food_max": spec.soft.max_food,
            "cpu_budget": spec.soft.cpu_budget,
            "memory_budget": spec.soft.memory_budget,
        },
        "processes": {
            "initial": spec.soft.initial_processes,
            "max": spec.soft.max_processes,
            "enforce_budget": spec.soft.enforce_budget,
        },
        "simulation": {
            "tick_interval": spec.tick_interval,
            "ticks": spec.ticks,
            "trajectory_every": spec.engine.trajectory_every,
            "heartbeat_every": spec.heartbeat_every,
            "snapshot_every": spec.engine.snapshot_every,
            "max_events": spec.soft.max_events,
            "food_spawn_interval": spec.soft.spawn.food_spawn_interval,
            "proc_spawn_interval": spec.soft.spawn.proc_spawn_interval,
            "out_dir": str(spec.engine.out_dir),
        },
        "logging": {
            "events": spec.engine.write_events,
            "population": spec.engine.write_population,
            "metrics": spec.engine.write_metrics,
            "trajectory": spec.engine.write_trajectory,
        },
        "pressure": {"mode": spec.soft.pressure.mode},
        "brain": dict(spec.brain),
    }


def dump_spec(spec: EnvSpec, path: Path) -> Path:
    """把规格写成 YAML（原子写，带 Windows 重试）。"""
    from simulation.runtime import atomic_write_text

    path = Path(path)
    text = yaml.safe_dump(spec_to_yaml_dict(spec), allow_unicode=True,
                          sort_keys=False)
    atomic_write_text(path, text)
    return path


__all__ = [
    "DEFAULT_HEARTBEAT_EVERY",
    "DEFAULT_TRAJECTORY_EVERY",
    "EnvSpec",
    "batch_specs",
    "dump_spec",
    "load_all",
    "load_spec",
    "spec_from_dict",
    "spec_to_yaml_dict",
    "stable_seed",
]
