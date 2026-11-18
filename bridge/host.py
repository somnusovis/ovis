"""HostState Bridge（Phase 3.3）：软环境 → `life.HostState`。

## 一句话

`life.Organism.step(st, behavior, host)` 要一个 `HostState`，
但软环境**没有宿主模拟器**（`life/host.py::HostSim` 不进来，见 §17.4）。
所以 bridge 必须**合成**一个：

```
SoftWorldState
      │  读（只读）
      ├──────────────────────────────▶ bridge.metabolism.project_from_state
      │                                        │
      │                                        ▼
      │                              HostResourceProjection（CU 口径）
      │                                        │
      ▼                                        ▼
 EnvironmentPressure  ────▶  project_host_state()  ────▶  life.HostState
                                        ▲
                                        │
                        derive_jitter() ─┘  ← 确定性派生噪声，不碰 RNG
```

## 为什么 jitter 不能来自软环境的 RNG（3.3 的核心裁定）

3.2 刚证明了一条性质，它是整个实验的确定性基础：

```
observe()  →  不改状态、不消耗 RNG、不改变未来
```

如果拿 `SoftEnvironment._rng` 去做宿主噪声：

```
observe() → RNG state 变 → 后续 food/process 的随机流变 → 整条轨迹变
```

那就把刚立住的性质砸了。反过来，完全去掉 jitter 又会让 `HostState`
变成一个过度理想化的确定函数 —— 生物能"精确预测"环境，适应行为就失去意义。

**所以走第三条路**：噪声是 `(seed, tick, organism_id, channel)` 的**纯函数**。

```
HostState = SoftEnvironment 投影  +  确定性派生 jitter
```

好处有两个：

1. **零侵入**：jitter 不消耗 RNG、不改 `SoftWorldState`，指纹纹丝不动；
2. **可当实验变量**：`jitter_amplitude ∈ {0, 0.02, 0.05}` 可以直接做 A/B，
   而**不需要动模拟器的随机流** —— 换 amplitude 不会让 food/process 的轨迹变。

## 方向纪律

| 禁止 | 原因 |
|---|---|
| 修改 `SoftWorldState` / `OrganismRecord` | 改输入 = 改世界状态，`restore` 立刻失效 |
| 消耗 `SoftEnvironment._rng` | 见上 |
| 用 `hash()` / `random` 做 jitter | `hash()` 对 str **每个进程加盐**（`PYTHONHASHSEED`），跨进程不可复现 |
| 把 jitter 写回环境 | 一个生物的观察会改变另一个生物看到的环境 → 隐式耦合 |

**jitter 只作用于观测，不作用于真实环境**：

```
真实 Soft Environment
├── actual cpu pressure = 0.60      ← 真值，jitter 不碰
└── organism observation
        ↓
      0.60 + jitter                 ← 只有这里加
```

`project_host_state(..., jitter_amplitude=0.0)` 就是**真值投影**；
检测累积（`update_suspicion`）应当用真值，观测用带 jitter 的那份。

## ⚠️ 默认 `jitter_amplitude = 0.0`（真值），不是 0.02

刻意的。理由：默认带噪声会让"想拿真值"的调用方**静默**拿到抖动值 ——
那是个不会报错的错。反过来，默认真值只会让"忘了加噪声"的一方拿到一个
略干净的世界，那是良性的（而且 `amplitude=0` 本来就是合法实验设置）。

推荐值在 `DEFAULT_JITTER_AMPLITUDE = 0.02`，由调用方显式传。

## 通道映射（mapping v1 —— 这是计划 §19.2 #5 的"最大未设计项"）

`life.HostState` 要 4 个归一化资源通道 + `monitor`，软环境只有 3 个维度。
两套模型是**独立设计**的，所以这必然是一次设计选择，不是"接上"。
口径定死如下（`EnvironmentPressure.resource` 的语义是**稀缺度**）：

| `HostState` | 来源 | 理由 |
|---|---|---|
| `cpu_free` | `1 - HostResourceProjection.cpu_ratio` | 算力：进程池 **CU** 占用（2b-A 投影） |
| `mem_free` | `1 - HostResourceProjection.memory_ratio` | 内存：进程池 **CU** 占用 |
| `disk_free` | `1 - pressure.resource_scarcity` | 存量/储备：软环境里"有多少存货" = 食物丰度 |
| `net_free` | `1 - pressure.memory` | 交互余量：**人头模型**内存压力 ↑ → 可承载交互 ↓ |
| `monitor` | `pressure.cpu` | 检测强度：**软环境自己就拿 `pressure.cpu` 当唯一压力信号**（见 `resources.pressure_multiplier`） |
| `suspicion` | `OrganismRecord.suspicion` | 宿主对该个体的怀疑度累积（见下） |
| `tick` / `uptime` | `state.tick` | 见下 |
| `restarts` | `state.reclaimed["proc"]` | §17.4 裁定：宿主"重启"对应 `SandboxProcess.expire()` |
| `regime_name` | `pressure.level` | 仅日志用，不进观测（与 `life` 一致） |

⚠️ **两个已知弱点，如实标注**：

1. **`net_free` 的理由最弱**（权重 0.1）。它用的是人头模型内存压力，
   与 `mem_free`（CU 口径）相关但不同源。这是 4 个通道里**第一个该被重新审视**的。
2. **`cpu_free` 与 `monitor` 来自两套不同口径**（CU 占用 vs 人头压力）。
   2b-A 明确写过"两者口径不同、不得混用" —— 这里**不是混用**：
   它们是两个**不同语义**的槽位（"还剩多少算力" vs "世界有多盯着我"），
   各自取最合适的口径。但这一点必须显式写下来，否则以后会被误读成混用。

## `suspicion` 为什么住在个体上

`life` 是 **1 宿主 ↔ 1 个体**（`LifeEnv` 的 docstring 原文："单个体、单宿主"）。
所以在 Digital Organism 里，"宿主对这个个体的怀疑度"是**个体侧状态**，
落在 `OrganismRecord.suspicion`。

它不是 `life.OrganismState` 的字段 —— 它对应 `life.HostState.suspicion`。
于是 `OrganismRecord` 是 `life.OrganismState` 的**超集**：

```
life.OrganismState 的 12 个字段   （无损存储，3.1）
+ 软环境独有：id / generation / location / hunger
+ 宿主侧每-个体量：suspicion        （3.3）
```

`update_suspicion()` 是 `life/host.py:123-129` 的**逐字移植**（去掉 regime 切换
与重启 —— 那两个在 Digital Organism 里没有对应概念）。它**不写回**，
调用方（3.4）负责把返回值写进 `rec.suspicion`。

## `tick` 与 `uptime` 为什么同值

`life` 里 `uptime` 会因为宿主重启归零。§17.4 已裁定 Digital Organism
**没有宿主重启这个概念**（只有进程回收），所以 `uptime == tick`。
保留两个字段是为了让 `life.OrganismState.vector()` 不缺输入。
`restarts` 仍记录累计进程回收数，但它**不**驱动 `uptime` 归零 ——
§17.4 的原文："两者各自触发、各自记账，**没有因果边**"。
"""

from __future__ import annotations

import hashlib
from typing import Any

from life.config import HostConfig
from life.host import HostState, clamp
from soft_environment.config import SoftEnvConfig
from soft_environment.state import OrganismRecord, SoftWorldState

from bridge import metabolism as mb

# 推荐幅度。**不是** `project_host_state` 的默认值 —— 默认是 0.0（真值），见模块 docstring。
DEFAULT_JITTER_AMPLITUDE: float = 0.02

# 参与 jitter 的通道 = `HostState` 的**环境观测通道**。
# 刻意不含 `suspicion` / `tick` / `uptime` / `restarts` / `regime_name`：
# 那些是"宿主对我的判断"与账本，抖动它们等于让生物对自己的处境产生幻觉。
# 第一版只模拟"环境观测存在微小扰动"这一性质。
JITTER_CHANNELS: tuple[str, ...] = (
    "cpu_free", "mem_free", "disk_free", "net_free", "monitor",
)

# 怀疑度的夹取上界。取自 `life/host.py:128`（死亡阈值是 1.00，上界是 1.5 —— 刻意不同）。
SUSPICION_MAX: float = 1.5

# 与 `life.HostConfig` 的默认值保持一致。
# `soft_environment` 不能 import `life`，所以 `OrganismRecord.suspicion` 的默认值
# 只能写成常量；一致性由 `bridge/tests/test_host.py` 锁住。
SUSPICION_START: float = HostConfig().suspicion_start


# --------------------------------------------------------------------------
# 确定性派生噪声
# --------------------------------------------------------------------------
def derive_jitter(*, seed: int, tick: int, organism_id: str, channel: str,
                  amplitude: float) -> float:
    """确定性派生噪声 ∈ `[-amplitude, +amplitude]`。**纯函数。**

    同样的输入永远得到同样的值；换 `tick` / `organism_id` / `channel` 都会变。

    ```python
    derive_jitter(seed=0, tick=183, organism_id="org_000007", channel="cpu_free", amplitude=0.02)
    # → 固定值，跨进程、跨平台、restore 后都一样
    ```

    ## 为什么用 `blake2b` 而不是 `hash()`

    Python 对 `str` 的 `hash()` **每个进程加盐**（`PYTHONHASHSEED`）——
    同一个字符串在两个进程里哈希值不同。用它做噪声会让
    "`restore` 后继续跑"与"连续跑"得到不同的环境观测，
    正好破坏 Phase 2a 立下的那条不变量。

    `hashlib` 没有这个问题。取 digest 前 8 字节当无符号整数，
    映射到 `[0,1)`，再线性拉到 `[-amplitude, +amplitude]`。

    `amplitude <= 0` → 恒返回 `0.0`（`amplitude=0` 是合法实验设置：关掉噪声）。
    负的 amplitude 是配置错误 → 报 `ValueError`，不静默取绝对值。
    """
    if amplitude < 0.0:
        raise ValueError(f"jitter amplitude 不能为负，收到 {amplitude}")
    if amplitude == 0.0:
        return 0.0

    key = f"{seed}|{tick}|{organism_id}|{channel}".encode("utf-8")
    raw = hashlib.blake2b(key, digest_size=8).digest()
    unit = int.from_bytes(raw, "big") / float(1 << 64)      # [0, 1)
    return round((unit * 2.0 - 1.0) * amplitude, 6)


def _jittered(name: str, base: float, *, seed: int, tick: int,
              organism_id: str, amplitude: float) -> float:
    """通道基础值 + 派生噪声，夹到 `[0,1]`（`HostState` 的资源通道是归一化量）。"""
    return clamp(base + derive_jitter(seed=seed, tick=tick, organism_id=organism_id,
                                      channel=name, amplitude=amplitude), 0.0, 1.0)


# --------------------------------------------------------------------------
# 投影：软环境 → HostState
# --------------------------------------------------------------------------
def project_host_state(
    state: SoftWorldState,
    rec: OrganismRecord,
    *,
    cfg: SoftEnvConfig,
    jitter_amplitude: float = 0.0,
    jitter_seed: int | None = None,
) -> HostState:
    """`SoftWorldState` + `OrganismRecord` → `life.HostState`。**只读。**

    ```
    jitter_amplitude = 0.0（默认）  → 真值投影。检测累积用这一份。
    jitter_amplitude = 0.02         → 生物看到的那一份（推荐值）。
    ```

    `jitter_seed` 缺省用 `state.seed`（在快照里，所以 `restore` 后一致）。
    显式给值可以让"噪声种子"与"世界种子"解耦，做对照实验。

    通道映射见模块 docstring 的表。**本函数不修改任何输入。**
    """
    proj = mb.project_from_state(state, cfg)
    p = state.pressure
    seed = state.seed if jitter_seed is None else jitter_seed
    tick = state.tick
    oid = rec.id

    def ch(name: str, base: float) -> float:
        return _jittered(name, base, seed=seed, tick=tick,
                         organism_id=oid, amplitude=jitter_amplitude)

    return HostState(
        tick=tick,
        cpu_free=ch("cpu_free", 1.0 - proj.cpu_ratio),
        mem_free=ch("mem_free", 1.0 - proj.memory_ratio),
        disk_free=ch("disk_free", 1.0 - p.resource),
        net_free=ch("net_free", 1.0 - p.memory),
        monitor=ch("monitor", p.cpu),
        suspicion=rec.suspicion,
        uptime=tick,
        restarts=int(state.reclaimed.get("proc", 0)),
        regime_name=p.level,
    )


def truth_host_state(state: SoftWorldState, rec: OrganismRecord, *,
                     cfg: SoftEnvConfig) -> HostState:
    """真值投影（`jitter_amplitude=0`）的显式入口。

    存在理由：检测累积必须用真值，而"传 `jitter_amplitude=0`"读起来
    像是随手写的默认值，容易被误改成带噪声的那份。给真值一个**名字**。
    """
    return project_host_state(state, rec, cfg=cfg, jitter_amplitude=0.0)


# --------------------------------------------------------------------------
# 检测累积（`life/host.py::HostSim.step` 的逐字移植，去掉 regime / 重启）
# --------------------------------------------------------------------------
def update_suspicion(
    suspicion: float,
    *,
    monitor: float,
    activity: float,
    risk: float,
    evasion: float = 0.0,
    detect_k: float | None = None,
    detect_decay: float | None = None,
) -> float:
    """本 tick 的怀疑度。**不写回** —— 返回值由调用方写进 `rec.suspicion`。

    逐字对应 `life/host.py:123-129`：

    ```python
    effective = monitor * (1.0 - evasion)
    suspicion = clamp(suspicion
                      + effective * (activity + risk) * detect_k
                      - (1.0 - effective) * detect_decay, 0.0, 1.5)
    ```

    `monitor` 应当传**真值**（`truth_host_state()` 的那份），不是带 jitter 的观测值 ——
    否则噪声就会通过怀疑度改变生物的命运，等于把"只影响观测"这条裁定绕过去。

    `detect_k` / `detect_decay` 缺省取 `life.HostConfig` 的默认值
    （0.020 / 0.010，与 `life.OrganismConfig` 同值）。
    """
    hc = HostConfig()
    k = hc.detect_k if detect_k is None else detect_k
    decay = hc.detect_decay if detect_decay is None else detect_decay

    effective = monitor * (1.0 - evasion)
    return clamp(
        suspicion
        + effective * (activity + risk) * k
        - (1.0 - effective) * decay,
        0.0, SUSPICION_MAX,
    )


def channel_values(host: HostState) -> dict[str, Any]:
    """调试 / 测试用的可读视图（**只读**）。"""
    return {
        "tick": host.tick,
        "cpu_free": host.cpu_free,
        "mem_free": host.mem_free,
        "disk_free": host.disk_free,
        "net_free": host.net_free,
        "monitor": host.monitor,
        "suspicion": host.suspicion,
        "uptime": host.uptime,
        "restarts": host.restarts,
        "regime_name": host.regime_name,
        "resource": host.resource,
    }


__all__ = [
    "DEFAULT_JITTER_AMPLITUDE",
    "JITTER_CHANNELS",
    "SUSPICION_MAX",
    "SUSPICION_START",
    "channel_values",
    "derive_jitter",
    "project_host_state",
    "truth_host_state",
    "update_suspicion",
]
