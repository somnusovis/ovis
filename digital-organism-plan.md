# Digital Organism —— 修订版实施计划

> **2026-09-28 主线更正**：用户将目标明确为基础电子生命的进化形态，要求 TUI/SSH 持续观察。
> 本文件保留为旧 LDM/仿生生命路线的历史依据；其中 Shared Brain 必选与 root 成功终点不再约束新主线。
> 当前实现及 VM 迁移口径见 `docs/electronic-life.md` 和 `docs/electronic-vm.md`。

> **本文档 = 主计划（Digital Organism 改造计划）× 计划补充（8 GB 资源约束）× 仓库实测校正。**
>
> 三份输入的关系：
> - **主计划**给出模块划分、目录结构、生命周期、实验设计（Phase 0~12）。
> - **计划补充**给出 8 GB 硬环境下的架构约束（共享 Brain / Governor / 压力分级 / 事件驱动批推理）。
> - **仓库实测**（本文第 2、7 节）是我实际读代码后必须加进来的东西：补充里的若干前提在本仓库**不成立或已被证伪**，主计划里有两处与现有代码**直接冲突**。
>
> **硬件口径（硬约束，不是建议值）**
> ```
> RAM     : 8 GB
> Storage : 80 ~ 100 GB
> ```
> 这两条从本版起是**一级设计约束**，在 Phase 0 就要写进代码，不是运行时才考虑。

---

## 0. 本版相对原计划改了什么

| # | 改动 | 依据 |
|---|---|---|
| 1 | 8 GB / 80–100 GB 升格为**一级设计约束 C1**，Governor 从"Phase 9 以后"提前到 **Phase 1** | 计划补充 §2 §17 |
| 2 | 明确 **Shared LDM Brain**：N 个生物共享一份权重，不各自起进程 | 计划补充 §1 |
| 3 | 调度改为 **事件驱动 + 批量推理**；实测确认 `decode_batch()` **已存在**，无需新写推理路径 | 计划补充 §8 §9 + 仓库实测 |
| 4 | 压力改为 **五级策略阶梯**（NORMAL / WARNING / CRITICAL / EMERGENCY / HARD_LIMIT），**kill 降为倒数第二级** | 计划补充 §4 + 本次裁定 |
| 5 | "计算即代谢"（每次 Brain 推理扣 energy）写入生物层 | 计划补充 §7 §15 |
| 6 | 新增 **§2 仓库实测现状**与 **§7 与 Phase 13c 的对接** —— 原计划缺失 | 本次勘察 |
| 7 | **裁决 `life/` 的处置**：主计划原本要新建 `organism/` + `evolution/`，但 `life/` 已实现其中大部分 | 本次勘察 |
| 8 | **修正"10M 共享 Brain"的默认规模**：容量在 ~2k 参数已饱和，10M 应降为可选上限而非默认 | Phase 13c 结论 |
| 9 | **修正内存瓶颈归因**：8 GB 下权重只占 ~40 MB，真正吃内存的是 torch 运行时 / 快照 / 日志缓冲 | 本次勘察 |

---

## 0.1 决策落定（2026-09-21）与 Phase 0 完成状态

以下 7 条**已定案**，不再作为开放问题：

| 项 | 决策 |
|---|---|
| **Q1 `life/`** | **冻结复用。不新建第二套 `organism/` + `evolution/`。** `life/` 管「生命」，LDM 管「脑」，两边通过 **Adapter** 接起来 |
| **Q4 第一里程碑** | **先"能活"再"能学"**（Phase 1~7 优先，学习在 Phase 8） |
| **Q5 Guest OS** | **不预设发行版**，以上机 RSS 实测为准（§4.1 现有数字全部是占位） |
| **调度器命名** | `ldm/agent/scheduler.py` 保留任务调度语义；新 tick 调度器用 `simulation/dispatcher.py` |
| **LDM Brain 容量** | 保留 `decode_batch()`，**暂不改模型容量** |
| **8 GB RAM** | **硬预算；Governor 优先级高于生态行为** |
| **80–100 GB 磁盘** | **硬预算；trajectory / checkpoint / snapshot 全部受配额控制** |

### Q1 的落地形态（这取代了本文档旧版的"新建 `organism/`"写法）

```
life/                              ← 管「生命」，冻结不动
├── organism.py    个体状态 / 生命机制基线
├── env.py         环境交互基线
├── host.py        宿主压力 / 扰动基线
├── evolution.py   现有演化算法（CEM + 配对基线）
├── fitness.py     现有 fitness
└── controller.py  生命周期控制
        ↕  Adapter（新增，唯一的新代码）
ldm/                               ← 管「脑」
├── model/         Brain
├── context/       感知 → DecisionContext
├── executor/      Action 执行
└── core/          协议
```

> **`life/` 管"生命"，LDM 管"脑"，两边通过 Adapter 接起来。**
> 不要为了目录漂亮，再造一套 `organism/`。

### Phase 0 / 1 / 2a / 2b-A / 2b-B / 2c / Q10 已完成

| 交付物 | 路径 | 状态 |
|---|---|---|
| 打包 + 测试收集修复 | `pyproject.toml` | ✅ 收集数 **211 → 429**，全量 **429 passed** |
| `life/` 冻结基线 | `runs/baselines/life-baseline-phase13/` | ✅ 12 文件 sha256 清单 + 归档副本 + `verify`（漂移检测已实测有效） |
| RSS 基线实测 | `runs/baselines/rss_baseline.{json,md}` + `rss_probe.py` | ✅ 10 个阶段独立子进程实测 |
| Resource Governor（观察模式） | `soft_environment/governor.py` + 26 项单测 | ✅ `enforce=False`，只采样 / 分级 / 记录 |
| **软环境骨架** | `soft_environment/{state,config,events,resources,processes,pressure,environment}.py` | ✅ Phase 2a |
| **Entity 适配器（单向）** | `soft_environment/adapters/entity_adapter.py` | ✅ 有 Validator 集成测试证明 |
| **仿真引擎 + CLI** | `simulation/{clock,snapshot,engine,cli}.py` | ✅ `run` / `verify` / `inspect`，`verify` 支持 `--splits` |
| **规模基线实验** | `runs/baselines/snapshot_baseline.{json,md}` + `snapshot_probe.py` | ✅ 125 组合网格，独立子进程 |
| **资源投影 Bridge（2b-A）** | `bridge/metabolism.py` + 24 项单测 | ✅ 纯函数单向投影，零侵入（指纹未变） |
| **预算闸门（2b-B）** | `soft_environment/config.py` + `processes.py` + 24 项单测 | ✅ 默认关，零行为变更；实测预算收紧后存活 40→9 |
| **VM 级 Runtime（2c）** | `simulation/{runtime,config_loader,launcher}.py` + `configs/environments/*.yaml` + `scripts/run.sh` + 38 项单测 | ✅ `./scripts/run.sh up/status/logs/down` 实测通过 |
| `life` / `soft_environment` / `simulation` / `bridge` 接入 pyproject | `pyproject.toml` | ✅ `packages.find` 与 `testpaths` 均已包含 |

**Phase 2a 的硬验收已达成**：`restore()` 后继续运行与连续运行**逐位一致**（详见 §20.2）。

**Phase 2b-A 的硬验收已达成**：投影纯函数、不修改输入、恢复后投影一致（详见 §20.7）；
且加完 bridge 后 2a 的 fingerprint 一字未变。

**Phase 2c 的硬验收已达成**：`./scripts/run.sh up` 一条命令起 4 个隔离环境，
`status` 看到 TICK/RSS，`down` 全部停止（详见 §20.9）。

**Phase 0 的三处仓库卫生缺口（原计划未预见）**：

```toml
# 修前 —— 三个缺口，任何一个都会让"测试全过"变成假命题
dependencies = ["pydantic>=2.5", "psutil>=5.9", "PyYAML>=6.0"]   # 缺 numpy(life 的硬依赖)
include      = ["ldm*", "dataset_generator*"]                    # 缺 life*
testpaths    = ["ldm/tests", "dataset_generator/tests"]          # 缺 life/tests

# 修后
dependencies = [..., "numpy>=1.24"]
include      = ["ldm*", "dataset_generator*", "life*", "soft_environment*"]
testpaths    = ["ldm/tests", "dataset_generator/tests", "life/tests", "soft_environment/tests"]
```

修前 `pytest` 只收集 **211** 项，`life/tests` 的 **22 项完全没跑** ——
"211 项全过"**不能**证明生命层没问题。修后 259 项。

---

## 1. 项目重定义

项目正式目标：

> 在独立虚拟机硬环境中运行一个由代码构成的最小数字生命体，使其在完全独立的软环境中完成感知、维持内稳态、觅食、行动、学习、繁殖、衰老、死亡，并通过环境压力和代际变化产生简单的适应与进化。

核心不是模拟"人类智能"，而是验证这条链：

```
环境 → 感知 → 内部状态变化 → 决策 → 行动 → 环境反馈 → 学习 → 生存/繁殖 → 下一代
```

最终形态：

```
Soft Environment  ↔  Digital Organism  ↔  LDM Brain
```

**项目名从"LDM（Local Decision Model）"改为"Digital Organism"**，但 `ldm/` 不废弃 —— 它降级为**生物的大脑**。

---

## 2. 仓库实测现状（必须先看）

### 2.1 已有资产（我实际读过的）

| 资产 | 状态 | 对新计划的意义 |
|---|---|---|
| `ldm/core/schemas/` | `Decision` / `ValidationResult` / `ToolSpec` / `TrajectoryStep` / `world_state` 齐全 | **协议层直接复用**，生物动作走 `Decision` 即可 |
| `ldm/core/protocols/model_interface.py` | `DecisionModel.decide(context) -> Decision` 抽象接口 | `brain_adapter` 只需实现这一层 |
| `ldm/model/decision_model.py` | `TorchDecisionModel`，`tiny` preset = 6 层 × 256 × FFN10 **≈ 10M 参数**（checkpoint 39.7 MB）；**已有 `decode_batch(contexts, bias) -> list[dict]`** | **批推理不需要新写**，补充 §9 的需求已满足 |
| `ldm/model/decision_model.py` | `RuleBasedModel` 也在同文件 | `--brain rule` 零成本可用 |
| `ldm/executor/` | `validator.py` / `executor.py` / `sandbox.py` | 生物动作的 Validator + Executor 复用 |
| `ldm/environment/hardware.py` | `HardwareCollector.collect()`（psutil） | **Governor 的真机数据源**，不用重写采集 |
| `ldm/environment/process.py` | `ProcessCollector(max_pids=200)` | 进程计数来源（注意：是**采集**，不是进程池管理） |
| `ldm/agent/scheduler.py` | **是任务队列调度器**（顺序跑 `Task`），不是 tick 调度器 | ⚠️ 命名冲突，见 §2.2 |
| `ldm/experience/` | Phase 11 Experience Layer（collect / compile / extractor / store / retriever / inject） | 经验层与生物 Memory 是**两个东西**，见 §8.4 |
| **`life/`** | **Phase 13 生命层已实现**：`host.py`（宿主闭环模拟器）/ `organism.py`（内部状态）/ `env.py`（Gym 风格闭环）/ `fitness.py` / `policies.py` / `controller.py` / `evolution.py`（CEM + ES）/ `config.py` / `tests/`（12 项单测） | ⚠️ **与主计划的 `organism/` + `evolution/` 大面积重叠**，见 §2.2 |
| `dataset_generator/` | world / tools / generator / validation / export | 数据工厂，按主计划扩 scenario 即可 |
| `runs/` | 540 MB，12 个 checkpoint × 39.7 MB ≈ 476 MB，其余为 jsonl | 磁盘策略参考，见 §4.2 |

### 2.2 三个必须在 Phase 0 裁决的冲突

**冲突 A —— `life/` 与 `organism/` + `evolution/` 重叠（最重要）**

主计划要新建 `organism/`（state / genome / metabolism / sensor / memory / learning / lifecycle / reproduction）与 `evolution/`（selection / mutation / lineage）。但 `life/` 已经有：

- `organism.py` 的 `OrganismState`：`energy / health / risk / knowledge / adaptation / age / copies / posture / alive / death_cause`
- `evolution.py`：完整的 CEM + ES，含**配对基线**方差削减（这是踩过坑才有的东西，见其 docstring）
- `fitness.py` / `policies.py` / `controller.py`：适应度评估 + 基线控制器 + 可演化控制器

**如果按原计划从零写 `organism/`，会造出第二套能量/健康语义和第二套演化器。**

**裁决（已定案，见 §0.1）**：**`life/` 冻结复用，不新建第二套 `organism/` + `evolution/`。**

```
life/                              ← 管「生命」，冻结不动
├── organism.py    个体状态 / 生命机制基线
├── env.py         环境交互基线
├── host.py        宿主压力 / 扰动基线
├── evolution.py   现有演化算法（CEM + 配对基线）
├── fitness.py     现有 fitness
└── controller.py  生命周期控制
        ↕  Adapter（新增，唯一的新代码）
ldm/                               ← 管「脑」
├── model/         Brain
├── context/       感知 → DecisionContext
├── executor/      Action 执行
└── core/          协议
```

> **`life/` 管"生命"，LDM 管"脑"，两边通过 Adapter 接起来。**
> 不要为了目录漂亮，再造一套 `organism/`。

**关键约束：共享数据结构与演化算法，不共享目标函数。** `life` 的 fitness 是"规避宿主检测"（suspicion / restart / copies），Digital Organism 的 fitness 是"觅食 / 繁殖 / 世代延续"。硬合并会让两套目标函数互相污染。两者各自一个 evaluator。

**由此产生的具体后果**（本文档后续章节已按此调整）：

| 原计划 | 改为 |
|---|---|
| 新建 `organism/`（state / genome / metabolism / sensor / memory / learning / lifecycle / reproduction） | **不建**。个体状态用 `life/organism.py`；新增的只有 **Adapter 层** |
| 新建 `evolution/`（selection / mutation / lineage） | **不建**。演化复用 `life/evolution.py`；代际统计作为 Adapter 的一个模块 |
| `OrganismState` 重定义 | 直接用 `life.OrganismState`，**只做加法**（加 `hunger` / `location` / `generation`） |
| `life/env.py` 被取代 | 保留为 `mode=legacy` 回归基线 |
| `life/fitness.py` 被合并 | 保持独立，**不合并** |

**冲突 B —— `scheduler` 同名**

`ldm/agent/scheduler.py` 是任务队列调度器。主计划新增的 `simulation/scheduler.py` 是 tick 调度器。建议改名：

```
simulation/dispatcher.py     # tick 调度 + 决策派发，避免与 ldm.agent.scheduler 混淆
```

**冲突 C —— `life` 未被 pytest 收集，也未被打包**

实测 `pyproject.toml`：

```toml
testpaths = ["ldm/tests", "dataset_generator/tests"]        # ← 缺 life/tests
[tool.setuptools.packages.find]
include = ["ldm*", "dataset_generator*"]                    # ← 缺 life*
```

后果：`pytest` **根本不会跑 `life/tests` 的 12 项单测**；`pip install .` 后 `import life` 失败。Phase 0 必须修，否则"现有测试全过"这条验收是假的。

---

## 3. 一级设计约束（计划补充正式升格）

以下七条从本版起写进代码，不是文档建议。

### C1 — 硬预算先于一切

```
VM RAM     : 8192 MB
VM Storage : 80 ~ 100 GB
ecosystem_budget_mb : 2048   # 首版固定值，实测 RSS 后收敛
```

任何模块新增常驻内存前，必须先回答"这笔账记在哪个科目"。详细拆解见 §4。

### C2 — 共享 Brain，绝不 N 份权重

```
        ┌───────────────┐
        │ Shared LDM    │   一份权重，一个进程
        │ Brain Engine  │
        └───────┬───────┘
                │
      ┌─────────┼─────────┐
      ↓         ↓         ↓
   Organism1 Organism2 Organism3
   (只有 state / memory / genome)
```

**100 个生物 ≠ 100 个模型进程。** 生物对象只有 `state + memory + genome`，Brain 权重全种群共享。

### C3 — 事件驱动 + 批量推理

每个生物有 `decision_interval`，不是每 tick 都调 Brain：

```
normal   5 ticks      hungry   2 ticks
critical 1 tick       resting  10 ticks
```

因此：

```
100 organisms  ≠  100 inference / tick
```

调度器收集"本 tick 需要决策的生物" → 组 batch → 一次 `decode_batch()` → 分发结果。

**实测结论：`TorchDecisionModel.decode_batch()` 已存在**，这条约束的落地成本只是调度器。

### C4 — 五级策略阶梯：**kill 是倒数第二级，不是第一反应**

原补充写的是"CPU 超阈值 → kill 一定量程序"。**改成策略阶梯**，
否则 8 GB 只是一个简单 watchdog，而不是"资源生态"：

```
监测
 ↓
压力状态
 ↓
策略选择
├─ NORMAL       继续
├─ WARNING      限制新资源（下调 food spawn / process spawn / 限繁殖）
├─ CRITICAL     暂停繁殖 + 降低 tick rate
├─ EMERGENCY    清理 sandbox 进程          ← kill 在这里，倒数第二级
└─ HARD_LIMIT   暂停实验（存 snapshot，等人工介入）
```

**第一阶段只做前两级**：Governor `enforce=False`，**只采样 / 分级 / 记录，不执行任何动作**。
理由：自动 kill 会让 Governor 自己变成新的不确定变量 —— 实验里出现的行为差异，
分不清是"生物适应了环境"还是"Governor 顺手杀了一批"。先把测量跑准，动作留到基线确定之后。

**硬边界**：环境只能处理**自己创建、自己标记的 sandbox process**。

```
Soft Environment → 自己的 Process Pool → 阈值 → kill → EnvironmentEvent
```

**绝不能**把 `sshd` / `systemd` / 数据库 / VM 服务当随机牺牲品。
这条由**结构性保证**兜底：`soft_environment/governor.py` **不提供任何"按 pid 杀进程"的接口**，
并有单测 `test_no_process_killing_api_exists` 守着 —— 一旦有人加了 `kill` / `terminate`
之类的方法，测试立刻变红。

### C5 — 计算即代谢

Brain 推理不是免费的：

```
每次 LDM decision:  organism.energy -= brain_cost
EAT:                food.energy +20，environment resource -1
```

生物因此天然面临 **"多思考 vs 多行动"** 的权衡。这是把 8 GB 限制变成生态规则的关键一步。

### C6 — 压力抽象为生物可感变量

生物看到的**不是** `free -m`，而是：

```json
{
  "environment_pressure": 0.81,
  "resource_scarcity": 0.72,
  "compute_availability": 0.19
}
```

> "这个世界正在变得拥挤，计算资源越来越稀缺。"

### C7 — 资源台账是硬指标

每个实验**必须**记录：

```
peak_ram  avg_ram  peak_cpu  avg_cpu
organism_count  process_count  inference_count  ticks
```

这样才能研究：单位计算资源 → 多少行为 → 多少生存时间 → 多少后代。

---

## 4. 硬件预算实测拆解

### 4.1 内存：8 GB 怎么分

```
VM 总内存            8192 MB
├── Guest OS + 基础服务       1200 ~ 1800 MB   (headless Linux + python 运行时)
├── Python 主进程 + torch     400 ~ 700 MB     (含权重 40 MB，见 §4.3)
├── Soft Environment          200 ~ 400 MB     (对象 + 事件队列)
├── Simulation + 生物群       100 ~ 200 MB     (≤32 个体)
├── 快照 / 日志缓冲           200 ~ 400 MB
└── 安全余量                  1500 ~ 2500 MB
─────────────────────────────────────────────
生态系统安全预算            约 2000 ~ 3000 MB
```

**首版固定 `ecosystem_budget_mb = 2048`，不把 8 GB 全吃。** 所有阈值参数化，上 VM 后按实测 RSS 收敛 —— 第一版**不要死写绝对值**。

> 与原补充的差异：原估 Host/Guest OS 约 2500 MB。headless VM 上偏高，我按 1200–1800 MB 记。这个数字上机后必须实测。

### 4.2 磁盘：80–100 GB 怎么分

当前实测占用：

```
项目总计      2.4 GB
├── data/       899 MB
├── data_v2/    870 MB
├── data_v3_mine 79 MB
├── runs/       540 MB   (其中 12 × 39.7 MB checkpoint ≈ 476 MB)
├── ldm/        1.9 MB
└── life/        84 KB
```

新实验预算：

| 科目 | 估算 | 依据 |
|---|---|---|
| checkpoint | ~8 GB | 4 个规模 × 100 世代，只留 best + last |
| **trajectory 日志** | **~467 MB / 实验**（32 个体 × 100k tick） | Phase 2a 实测：**146 B / 个体 · tick**，严格线性 |
| metrics 日志 | ~21 MB / 实验 | Phase 2a 实测：~207 KB / 1000 tick（与 population 无关） |
| population 日志 | ~8 MB / 实验 | Phase 2a 实测：~82 KB / 1000 tick |
| 快照 | **~0.3 MB / 实验**（20 份） | Phase 2a 实测：population=32 时单份 **16.8 KB** |
| 数据工厂产物 | ~5 GB | 参照现有 data/ 量级 |

**注意估算顺序被 Phase 2a 推翻了**：原先把快照列为大头、日志列为小项。
实测正相反 —— **trajectory 日志是快照的 277 倍**。配额要压的是日志。

**保留策略（Phase 0 落地）**

```
max_snapshots      = 20   / 实验
max_checkpoints    = 2    / 实验（best + last）
日志轮转           : 单文件 > 256 MB 即切分 + gzip
实验归档           : 单个实验目录 > 4 GB 报警
全局报警           : runs/ > 40 GB 停止新实验并提示归档
```

80–100 GB 够用，但**不设策略的话，checkpoint 是第一个撑爆磁盘的东西** —— 现在 12 个文件就吃掉 476 MB。

### 4.3 关键修正：8 GB 下的瓶颈**不是模型权重**（**已实测确认**）

补充材料里写"LDM Brain：约 500~1000 MB"。这个数**量级对，但归因错了**。
Phase 0 实测（`runs/baselines/rss_baseline.md`，10 个阶段独立子进程，OS 计数器取峰值）：

| 阶段 | RSS (MB) | 相对启动 |
|---|---|---|
| 裸 Python 解释器 | 23.2 | 下界 |
| `+ numpy` | 34.1 | +10.6 |
| `+ life/` 导入 | 36.2 | +12.8 |
| `+ ldm/` 导入 | 23.5 | **+0.0**（惰性导入，几乎零成本） |
| `+ torch` | 200.4 | **+176.9** |
| `+ 10M 模型` | 319.0 | +295.4 |
| 单条推理 | 316.4 | — |
| batch 16 | 343.9 | — |
| batch 64 | 397.2 | — |
| life 模拟器跑 600 tick | 36.0 | +12.4 |

推导：

```
10 408 859 参数 × 4 B (fp32)  =  39.71 MB      ← 权重本体
torch 运行时本身              = 177.2 MB      ← 是权重的 4.5 倍
模型加载总增量                = 295.8 MB      ← 权重只占其中 13%
```

**推论（重要）**：把 Brain 从 10M 缩到 2k 参数，**省下的内存是噪声级别**（39.7 MB → 8 KB）。所以：

> **"用共享 Brain 省内存" 这个论证，省的是"N 个进程"的运行时开销，不是"N 份权重"的存储开销。**
> **Brain 的规模应该由「任务需要多少表达力」决定（§7.1），不应该由内存预算决定。**

真正的内存杠杆只有三个：**① 进程数 ② 快照/日志缓冲 ③ batch 大小**。
Governor 应该盯这三个，而不是盯模型参数量。

**batch 化的收益也是实的**（同样实测）：

| batch | ms / item | 加速 | RSS (MB) |
|---|---|---|---|
| 1 | 7.93 | 1.00× | 316.4 |
| 16 | 3.48 | 2.28× | 343.9 |
| 64 | 3.08 | **2.57×** | 397.2 |

⟹ 计划 §10.2 的"事件驱动 + 批推理"**主要收益是省时间**，内存只多 80 MB。

**重要边界**：以上全部是 **Windows 开发机（15.7 GB RAM）** 的口径，不是目标 8 GB VM。
`Guest OS idle RSS` / Linux 版 torch 占用 / swap 行为**本机测不到**，
按 Q5 裁定：**不预设发行版，上机后按实测重算 §4.1 那张表**。现有数字是占位。

---

## 5. 架构与目录

### 5.1 反馈回路

```
        ┌──────────────────────┐
        │  Hard VM: 8 GB       │
        │  Storage: 80-100 GB  │
        └──────────┬───────────┘
                   ↓
              Monitor / Governor          ← C1 C7
                   ↓
            Resource Pressure
                   ↓
        ┌──────────────────────┐
        │   Soft Environment   │          ← C4 C6
        └──────────┬───────────┘
                   ↓
              Organisms                    ← C2 C5
                   ↓
                Action
                   ↓
          Resource Consumption
                   │
                   └──────────────→ Monitor
```

> **8 GB 不是限制，是这个系统的"资源生态"。**

### 5.2 目录（在实测现状上修正）

```
project/
├── ldm/                          # 原样保留，升级为生物大脑
│   ├── core/          ← 协议层（Decision / ToolSpec / TrajectoryStep）
│   ├── model/         ← Brain（TorchDecisionModel + RuleBasedModel）
│   ├── executor/      ← Action Validator + Executor
│   ├── environment/   ← hardware.py / process.py 供 Governor 采集
│   ├── context/       ← 感知压缩
│   ├── experience/    ← Phase 11 经验层（与生物 Memory 不同，见 §8.4）
│   ├── agent/         ← 注意：scheduler.py 是任务调度器，别复用
│   └── training/ evaluation/ data/ world/ tools/
│
├── dataset_generator/            # 原样保留，扩 scenario
│
├── life/                         # ★ 冻结复用：管「生命」（§0.1 Q1 裁定）
│   └── organism.py env.py host.py evolution.py fitness.py controller.py
│
├── bridge/                       # ★ 新增：唯一的「生命 ↔ 脑」适配层
│   ├── sensor.py                 # EnvironmentState → life 的 19 维观测（扩 hunger/stress/location）
│   ├── brain_adapter.py          # 观测 → DecisionContext → Shared Brain → Decision
│   ├── actions.py                # 五个基础行为 → ToolSpec（走 ldm.executor）
│   ├── genome.py                 # 可遗传参数（在 life.OrganismState 之外，不动 life）
│   ├── metabolism.py             # 能量/代谢（含 C5 计算即代谢）
│   ├── lifecycle.py              # 出生/老化/死亡/尸体回流
│   ├── reproduction.py           # 繁殖 + mutation（调用 life/evolution 的算法）
│   └── memory.py                 # 个体近期经验（≠ ldm/experience，见 §8.4）
│
├── soft_environment/             # 新增：软环境
│   ├── governor.py               # ✅ Phase 1 已完成（观察模式，enforce=False）
│   ├── environment.py  state.py        resources.py
│   ├── processes.py    pressure.py     events.py
│   ├── monitor.py
│   └── adapters/host_monitor.py        # 接 ldm.environment.hardware
│
├── simulation/                   # 新增：模拟器
│   ├── engine.py       clock.py        dispatcher.py   # ★ 不叫 scheduler
│   ├── population.py   snapshot.py
│   └── cli.py
│
├── monitoring/                   # 新增
│   ├── metrics.py      recorder.py     replay.py   exporter.py
│
├── runs/baselines/               # ✅ Phase 0 已完成
│   ├── life-baseline-phase13/    # life/ 冻结基线（sha256 + 归档 + verify）
│   ├── rss_probe.py  rss_baseline.py  rss_baseline.{json,md}
│   └── governor.jsonl
│
└── runs/
    ├── experiments/  population/  organisms/  reports/
```

---

## 6. 现有模块重新定位

| 现在 | 新定位 |
|---|---|
| `ldm/core` | 生物与环境的协议层 |
| `ldm/world` | 世界状态存储与快照 |
| `ldm/context` | 生物感知信息压缩（`OrganismContextAdapter` 入口） |
| `ldm/model` | **Shared Brain** |
| `ldm/executor` | Action Validator + 执行 |
| `ldm/training` | Brain 学习 |
| `ldm/evaluation` | 行为/生存评估 |
| `ldm/environment/hardware.py` | **Governor 的真机采集源** |
| `ldm/agent/scheduler.py` | ⚠️ 任务队列调度器，**不用于 tick** |
| `life/host.py` | 宿主压力模拟器（pressure 上游） |
| `life/evolution.py` | 演化优化器（CEM + 配对基线） |
| `life/controller.py` | Brain 的轻量候选实现 |
| `life/fitness.py` | 规避型 fitness（独立，不合并） |
| `dataset_generator/world` | Synthetic Soft World |
| `dataset_generator/tools` | Soft Environment Tools |
| `dataset_generator/generator` | 生物场景 / 行为数据生成 |
| `Trajectory` | Life Trace |
| `HardExampleStore` | Survival / Behavioral Failure |
| `RuleTeacher` | Survival Teacher |
| `TorchDecisionModel` | Organism Brain |

---

## 7. 与 Phase 13c 结论的对接（**本版最重要的修正**）

原计划（主计划 §51 Phase 7/10、补充 §1）默认了三个前提。**其中两个已被本仓库自己的实验证伪。**

### 7.1 已被证伪的假设

**假设一：「10M 共享 Brain 是合适的默认规模」** → **不成立。**

`runs/phase13c_expressivity_vs_optimizer.md` 实测：

| 结构 | 参数量 | BC fitness | vs teacher |
|---|---|---|---|
| linear | 140 | 55.69 | 9.4% |
| **mlp_s** | **1 927** | **590.09** | **100.2%** |
| mlp_m | 5 895 | 588.84 | 100.0% |
| mlp_l | 36 487 | 588.62 | 99.9% |

> **1 927 参数的 MLP 就能完整表达最优已知策略（克隆体 590.09 = 启发式的 100.2%）。
> 容量在 ~2k 参数之后完全饱和。10M 是它的 5000 倍。**

**修正**：Shared Brain 的**默认规模应是 2k ~ 36k**，`tiny`(10M) 降级为"容量上限探针"，只在任务复杂度真的需要时才上。结合 §4.3：反正 10M 权重也只占 40 MB，所以**规模选择应该由"任务需要多少表达力"决定，而不是由内存决定**。

**假设二：「学习会自然发生，主要卡在容量」** → **不成立。**

Phase 13c 的归因是干净的：**同一个 1 927 参数的结构，BC 能到 590，CEM 只到 327.75。**

> **45% 的差距是优化器的锅，不是容量的锅。瓶颈是信用分配（credit assignment）** ——
> 在 regime 切换 + 长程 600 tick + 噪声回报（std ≈ 140）的条件下，黑箱演化找不到一个 1.9k 参数网络就能表达的策略。

**修正**：生物层的学习机制（§12）**必须直接针对信用分配设计**，不能只是"加个 Q 表然后期待它收敛"。已知有效方向（Phase 13c §六）：稠密奖励整形 / 课程学习（短 horizon → 长）/ 分层分解 / DAgger 式交互模仿。

### 7.2 仍然成立的假设

**假设三：「环境反馈是唯一监督信号」** —— 仍然成立，且被 `life/` 的非退化验证支撑：

| 策略 | fitness | 存活 tick | 死因 |
|---|---|---|---|
| random | 52.1 ± 11.4 | 39.1 | STARVED 60/60 |
| always_consume | 152.4 ± 38.0 | 210.6 | CLEARED 25 / DETECTED 35 |
| energy_only（监测盲） | 296.2 ± 39.6 | 269.2 | CLEARED 55 |
| monitor_blind_robust | 325.7 ± 116.1 | 347.5 | DETECTED 55 |
| **heuristic（监测感知）** | **566.6 ± 140.6** | **525.1** | **SURVIVED 43** |

**可学空间 = +240.9 已经就位。** 这个环境不是退化的，值得往上建生物层。

### 7.3 由此推出的三条设计纪律

1. **Brain 规模从 2k 起步**，逐级放大只在"表达力探针"证明不够时进行。
2. **每加一层学习机制，必须先证明它真的改善了行为**（同口径 holdout fitness），不接受"loss 降了"。
3. **BC / Teacher 是合法工具**（已被证明能到 100% teacher），不要教条式地只用演化。但必须诚实标注：**BC 用的是 teacher 的稠密监督，不是环境反馈**，它证明的是表达力，不是"能自己学会"。

---

## 8. 生物层设计

### 8.1 生物必须极小

```python
class Organism:
    id
    generation
    energy
    health
    stress
    hunger
    age
    lifespan
    location
    genome
    memory
    alive
```

**不要**：

```
每个 organism 一个 Python subprocess
每个 organism 一个模型
每个 organism 一个数据库
每个 organism 一个浏览器
```

**落地方式（§0.1 Q1 裁定：不新建 `organism/`）**：

个体状态**直接就是** `life/organism.py` 的 `OrganismState`，一个字段都不改。
Digital Organism 需要的新字段放在 **`bridge/` 的扩展视图**里，不侵入 `life/`：

```python
# life/organism.py —— 冻结，不动
OrganismState:
    energy, health, age, alive, death_cause
    risk          # 暴露度
    knowledge     # 对环境的认知
    adaptation    # 对压力变化的适应
    copies, posture
    last_energy_delta, last_suspicion_delta

# bridge/life_view.py —— 新增，只读扩展视图（不改 life）
class OrganismView:
    state: life.OrganismState          # 直接持有，不包装成第二套语义

    # 派生量：算出来，不存储、不演化
    @property
    def hunger(self) -> float:          # = 1 - energy / max_energy
        ...
    @property
    def stress(self) -> float:          # 见 §8.3
        ...

    # 环境侧字段（不属于 life 的个体状态）
    location: str
    organism_id: str
    generation: int
    genome_id: str
    lifespan: int
```

**为什么用"扩展视图"而不是"改 `life` 加字段"**：

- `life/` 有冻结基线与 22 项单测，改它就要升级基线，失去"改造引入回归"的判定能力；
- `hunger` / `stress` 是**派生量**，存下来就会和 `energy` 不一致（两个真相源）；
- `location` / `generation` 属于**环境侧**，不属于 `life` 定义的个体内部状态。

**观测向量**：`life` 的 19 维观测已就绪且经过验证。`bridge/sensor.py` 只在其上追加 `hunger / stress / location / 环境压力三元组`，**不要重写观测编码**。

### 8.2 Genome（可遗传参数）

```json
{
  "metabolism_rate": 1.0,
  "exploration_bias": 0.5,
  "risk_tolerance": 0.5,
  "learning_rate": 0.1,
  "reproduction_threshold": 80,
  "lifespan": 1000,
  "sensor_radius": 5
}
```

严格区分三件事：

```
Genome        → 可遗传
Memory        → 不遗传
Brain weights → 第一阶段全种群共享（不是基因）
```

第一阶段研究：**不同基因参数 → 不同行为 → 不同生存结果**。第二阶段才考虑神经网络参数能否遗传。

### 8.3 Hunger 与 Stress（不让 Brain 自己算）

```
hunger = 1 - energy / max_energy

stress = cpu_pressure × 0.4
       + resource_pressure × 0.4
       + local_density × 0.2          # 归一化到 [0,1]
```

### 8.4 Memory vs Experience Layer（**不要混**）

`ldm/experience/` 是 Phase 11 的**跨 episode 经验库**（编译 / 检索 / 注入，服务于任务成功率）。生物 `memory` 是**个体内的近期经验**（服务于生存）。

```
ldm/experience/  →  共享的、跨个体的、可训练的知识库
bridge/memory    →  个体私有的、随死亡消失的、不遗传的经验
```

两者不要合并。`bridge/memory.py` 只保存**最近 N 条经验**（受 C1 内存约束）。

### 8.5 五种基础行动

第一版只保留：`SEARCH / MOVE / EAT / REST / REPRODUCE`。以后再加 `INSPECT / STORE / AVOID / COMMUNICATE / INTERACT`。

全部继续走现有 `Decision`：

```json
{"action_type": "tool_call", "tool_id": "organism.eat", "target_id": "food:17", "arguments": {}}
```

ToolSpec 权限映射：

```
organism.search     permission: query   risk: low
organism.move       permission: query   risk: low
organism.eat        permission: query   risk: low
organism.rest       permission: query   risk: low
organism.reproduce  permission: write   risk: medium
```

**Brain 不需要知道自己已经从 `filesystem.read` 变成了 `organism.eat`** —— 它仍然只是 `State → Decision`。

---

## 9. 软环境层

### 9.1 不是假的 JSON，是真状态机

```
EnvironmentState
├── resources           # 食物池
├── virtual_processes   # 受控进程池
├── virtual_files / virtual_users
├── locations
├── pressure            # 五级阶梯（见 §10.1）
├── events
└── population
```

**软环境提供资源，也制造约束。**

### 9.2 食物与虚拟进程

```json
{"id": "food_0017", "type": "energy", "location": "zone_03",
 "energy": 20, "spawn_tick": 300, "expire_tick": 600}
```

```json
{"pid": "proc_17", "name": "...", "cpu_cost": 8, "memory_cost": 2,
 "resource_yield": 10, "state": "...", "lifetime": N}
```

**虚拟进程不是真实主机进程。** 它们是软环境自建的生态对象，作为资源 / 竞争对象 / 环境负载 / 事件触发源。

生成规则：

```
资源过剩 → 生成率下降
资源过低 → 生成率提高
CPU 压力高 → 可下调生成率
```

### 9.3 规模硬上限（C1）

```
max_virtual_processes = 64
max_food              = 128
max_events            = 10000
max_snapshots         = 20
```

达到上限：`spawn() → reject / defer`，**不是继续生成**。

### 9.4 环境事件

```
FOOD_SPAWNED / FOOD_EXPIRED
PROCESS_CREATED / PROCESS_KILLED
RESOURCE_SHORTAGE
CPU_PRESSURE_RISE / CPU_PRESSURE_DROP
ENVIRONMENT_DISTURBANCE
ORGANISM_BORN / ORGANISM_DIED / REPRODUCTION
```

与现有 `ldm/core/schemas/world_state.EnvironmentEvent` 保持兼容。

### 9.5 Sensor：限制视野

```
EnvironmentState → Sensor → Observation
```

```json
{
  "self": {"energy": 32, "health": 0.86, "hunger": 0.68, "stress": 0.21},
  "environment": {"cpu_pressure": 0.74, "resource_pressure": 0.53},
  "nearby": {"food_count": 3, "process_count": 7}
}
```

**不要看到全地图。** `sensor_radius = genome.sensor_radius`（首版 5），以后可作为可遗传参数 —— 于是"高感知 vs 低感知"本身成为进化变量。

### 9.6 压力来源

```
默认模式 : 纯模拟值（本地开发，可复现）
VM 实验模式: psutil 读 Guest OS 真实值 → 映射为 Soft Environment Pressure
```

真机采集**直接复用 `ldm/environment/hardware.py` 的 `HardwareCollector`**，不要重写。

---

## 10. Governor 与调度器

### 10.1 Resource Governor（`soft_environment/governor.py`）—— ✅ 已完成

不属于生物，也不属于 Brain。**这是整个实验的基础设施，所以排在 Phase 1，不是 Phase 9。**

**已实现**（`enforce=False` 观察模式，26 项单测）：

```
采样 → 分级 → 记录
```

裁定要求记录的 7 项，逐项对应：

| 字段 | 含义 |
|---|---|
| `cpu_pct` | 整机 CPU 占用 |
| `rss_mb` | **本进程（生态）RSS** |
| `mem_available_mb` | 整机可用内存 |
| `swap_used_mb` | swap 已用 |
| `process_count` | 整机进程数 |
| `disk_used_gb` / `disk_free_gb` | 磁盘已用 / 可用 |

外加三个派生量：`ram_used_frac`、`disk_used_frac`、`swap_growth_mb_s`、
以及最直接的一条 **`eco_budget_used_frac = rss_mb / ecosystem_budget_mb`**。

**五级策略阶梯**（声明完整，第一阶段不执行）：

```
NORMAL       继续
WARNING      限制新资源（food spawn / process spawn / 限繁殖）
CRITICAL     暂停繁殖 + 降低 tick rate
EMERGENCY    清理 sandbox 进程
HARD_LIMIT   暂停实验（存 snapshot）
```

**为什么第一阶段不自动 kill**：自动 kill 会让 Governor 自己变成新的不确定变量。
先把测量与判定跑准，动作留到基线确定之后再开（把 `enforce` 打开）。

**"整机还剩 2 GB" 和 "生态自己吃了 2 GB" 是两件事。** 后者才是要控制的 ——
所以 `eco_budget_used_frac` 与整机 `ram_used_frac` **分开判定**，两者都进原因列表。

**红线（结构性保证，不靠自觉）**：模块内**不存在**任何"按 pid 杀任意进程"的接口。
单测 `test_no_process_killing_api_exists` 扫描模块级符号、`Governor` 方法、以及源码中的
`os.kill` / `.terminate()` / `.kill()` 调用 —— 一旦出现就变红。

用法：

```bash
# 观察模式（默认，第一阶段就用这个）
python -m soft_environment.governor --duration 60 --interval 1 --budget-mb 2048

# 日志落到 runs/governor.jsonl，每行一条完整 reading
```

### 10.2 Tick Dispatcher（`simulation/dispatcher.py`）

**不要**：

```python
for organism in organisms:
    organism.brain.decide()          # ← N 次单条推理
```

**要**：

```
Scheduler → 哪些生物现在需要决策？ → 组 Context Batch
          → Shared LDM 批量推理（decode_batch，已存在）
          → Decisions → 执行 Action
```

理想链路：

```
Organisms → Context Batch → LDM Batch Inference → Decisions
```

**这对小模型尤其合适**：2k 参数的 MLP 单条推理的 Python 开销远大于矩阵计算，批量化收益极高。

### 10.3 唯一总调度器（`simulation/engine.py`）

每 Tick 固定顺序，**不允许模块自己随意调用**：

```
 1. Soft Environment 更新
 2. 环境压力更新（Governor）
 3. 资源生成
 4. 生物获得 Observation
 5. 更新 hunger / stress
 6. 判定谁需要决策 → LDM 批量 decide()
 7. Validator
 8. Environment 执行动作
 9. 返回 Observation
10. 更新 energy（含 brain_cost，C5）
11. 写入 memory
12. learning update
13. age++
14. reproduction check
15. death check
16. 记录 Life Trace
17. 记录资源台账（C7）
```

确定性顺序 → 可 replay。

### 10.4 快照 / 恢复

```
snapshot() / restore()
保存：environment / population / organisms / genomes / memories / random seed / tick
路径：runs/experiments/e001/tick_000100.json
```

---

## 11. 生命周期 / 代谢 / 繁殖 / 遗传

### 11.1 生命周期

```
BIRTH → SENSE → HOMEOSTASIS → DECIDE → ACT → OBSERVE
     → METABOLIZE → LEARN → AGE → REPRODUCE? → ALIVE?
                                          ├─ yes → SENSE
                                          └─ no  → DEATH
```

### 11.2 代谢方程

```
energy(t+1) = energy(t)
            + food_energy
            - basal_cost
            - action_cost
            - stress_cost
            - brain_cost          # C5，每次推理
```

```
每 tick 基础消耗 : 1
MOVE -2   SEARCH -2   EAT -1   REST 0   REPRODUCE -20
每次 LDM decision : energy -= brain_cost
food.energy       : 10 ~ 30
```

### 11.3 死亡

死因必须记录：`STARVATION / HEALTH_ZERO / AGE_LIMIT / ENVIRONMENT_DISTURBANCE / DETECTED / CLEARED`（后两者来自 `life` 语义）。

```json
{"event": "ORGANISM_DIED", "organism_id": "org_013", "generation": 8, "cause": "STARVATION"}
```

### 11.4 尸体回流

```
Organism Death → corpse resource → environment resource pool
```

形成闭环：`出生 → 生存 → 繁殖 → 死亡 → 资源回归环境`。

### 11.5 繁殖

条件：

```
energy >= reproduction_threshold
health >= 0.7
age >= min_reproduction_age
alive == true
```

父代 `energy -= reproduction_cost`；子代：

```
generation = parent.generation + 1
energy     = initial_child_energy
age        = 0
memory     = empty          # 不遗传
genome     = mutate(parent.genome)
```

### 11.6 Mutation

第一版只让连续参数微变：

```
new_value = old_value + random_delta
random_delta ∈ [-mutation_rate, +mutation_rate]
clamp 到 [min_value, max_value]
```

### 11.7 Selection 不直接"杀弱者"

让真实环境决定谁留下：

```
资源 → 行为 → 能量 → 生存时间 → 繁殖次数 → 后代数
```

比写 `if fitness < 30: delete` 更符合项目目标。

---

## 12. 学习机制（针对信用分配瓶颈）

### 12.1 第一阶段不要在线改 Transformer 权重

```
bridge/memory.py + bridge/learning.py
```

每次行为保存：

```json
{"state_key": "hunger_high_food_near", "action": "organism.search",
 "result": "food_found", "reward": 5}
```

维护 `Q(state, action)`：

```
成功 +5   失败 -2   死亡 -10
```

### 12.2 职责划分

```
LDM base policy  →  做基础决策
Learning Memory  →  调整个体倾向
```

```
action_preference = LDM base policy + individual memory
```

于是**同一个共享模型也能产生不同个体行为** —— 这是"共享 Brain 不导致行为同质化"的关键机制。

### 12.3 针对信用分配的三项干预（Phase 8 起逐项验证）

按 Phase 13c 指出的方向，**每一项都必须用同口径 holdout fitness 验证**，不接受 loss 指标：

1. **稠密奖励整形** —— 已有基础：`life/env.py` 的每 tick 稠密奖励（`R_SURVIVE / R_RISK / R_ADAPT / R_DANGER / R_HUNGRY`）可直接复用其口径。
2. **课程学习** —— 先短 horizon（如 100 tick）再放到 600+。
3. **分层分解** —— 先学"何时切换策略"，再学"策略内干什么"。`life` 的 `posture` 机制天然支持这个分解。

**DAgger 式交互模仿作为可选增强**：BC 已被证明能到 100% teacher（§7.1），所以"用 teacher 补自己轨迹"是一条已知可行路径。但必须诚实标注它用的是稠密监督而非环境反馈。

### 12.4 明确禁止（第一阶段）

```
复杂神经进化
在线修改 Transformer 参数
多脑融合
复杂通信协议
```

---

## 13. 评价体系

不能只看 action accuracy。四层：

```
第一层  Action Accuracy / Target Accuracy / Argument Accuracy
第二层  Food Acquisition Rate / Survival Rate / Average Lifespan / Energy Efficiency
第三层  Reproduction Rate / Children per Parent / Population Stability
第四层  Behavior Diversity / Genome Diversity / Learning Improvement / Generation Improvement
```

**Fitness 不要只定义一个。** 记录原始指标，最后才加权：

```
survival_time  energy_efficiency  food_efficiency  offspring_count
reproduction_success  learning_gain  environment_adaptation
```

实验报告里**必须保留原始指标**，不能只报加权值。

**加上 C7 的资源维度**（这是本版新增的第五层）：

```
第五层  peak_ram / avg_ram / peak_cpu / inference_count
        → 单位计算资源产出多少行为 / 生存时间 / 后代
```

最终重点观察：

```
Generation  Population  Average Lifespan  Average Energy
Food Acquisition  Reproduction  Deaths  Genome Diversity  Behavior Diversity
```

期望形态：

```
Gen 1   population = 32   survival = 18%
Gen 10  population = 41   survival = 39%
Gen 50  population = 74   survival = 57%
```

比 `loss = 0.031` 有意义得多。

---

## 14. 开发阶段（重排后）

```
Phase 0   冻结 + 仓库卫生                       ✅ 已完成
Phase 1   Resource Governor + 硬预算台账        ✅ 已完成（观察模式）
Phase 2a  Soft Environment 骨架 + 规模基线实测  ✅ 已完成
Phase 2b-A 资源投影 Bridge（单向投影）           ✅ 已完成
Phase 2b-B 资源模型接通（预算闸门）              ✅ 已完成（默认关，零行为变更）
Phase 2c  VM 级 Runtime（多实例 + Launcher）     ✅ 已完成
Phase 3   Organism View（life 扩展视图，不新建 organism/）
Phase 4   Sensor / Bridge（含 sensor_radius）
Phase 5   Brain Adapter + Shared Brain + Tick Dispatcher
Phase 6   五个基础行动（ToolSpec 接入）
Phase 7   Metabolism / Lifecycle（含计算即代谢）
Phase 8   Memory / Learning（针对信用分配）
Phase 9   Reproduction / Genome / Mutation
Phase 10  Population 1 → 4 → 8 → 16 → 32
Phase 11  Environment Pressure 接入（五级阶梯 + 只清理 sandbox）
Phase 12  重新训练 LDM（data_generator 扩 survival scenario）
Phase 13  进化实验
```

分组：

```
①~⑦  = 生物能够活
⑧~⑨  = 生物能够学习 / 繁殖
⑩~⑫  = 生物能够进化
⑬    = 开始研究
```

### Phase 2a 子目标（细目，2026-09-21 补全）

```
2a.1 Environment state          ✅  SoftWorldState / Food / SandboxProcess / EnvironmentPressure
2a.2 Resource system            ✅  resources.py（生成 / 到期回收 / 丰度调制）
2a.3 Sandbox process system     ✅  processes.py（容量 reject / 到期回收）
2a.4 Event system               ✅  events.py（有界 FIFO + 轻量 SoftEvent）
2a.5 Snapshot / restore         ✅  含 RNG state，逐位一致
2a.6 Resource Governor          ✅  governor.py（观察模式，五级阶梯）
2a.7 Multi-instance launcher    ✅  移入 Phase 2c 并完成（simulation/launcher.py）
2a.8 Runtime status             ✅  移入 Phase 2c 并完成（run.sh status）
2a.9 Per-environment logs       ✅  移入 Phase 2c 并完成（runs/environments/<env>/）
2a.10 Memory budget test        ✅  移入 Phase 2c 并完成（plan_startup 闸门 + 实测 30 MB/环境）
```

**为什么 2a.7~2a.10 单独拆成 Phase 2c 而不是塞回 2a**：
2a 的验收标准是"**状态对象正确 + 确定性可恢复 + 规模有数据**"，
这四条已经达成并锁住（348 项测试）。
多实例 Runtime 是**另一层**（进程管理 / 配额分配 / 日志分区），
它依赖的是 2b-B 之后的资源模型，而且它自己有独立的验收口径。
塞回 2a 会让 2a 的"完成"定义变模糊 —— 分成 2c 后，
"2a 已完成"这句话才是一个可复核的断言。

### Phase 2c 交付定义（VM 级 Runtime）

```
VM
├── 1 个 Resource Governor        ← VM 级，唯一（§17.5）
├── 1 个 Environment Manager      ← VM 级，唯一
└── N 个独立 Soft Environment     ← 独立 Python 进程，互不牵连
        ├── World / Food / Process / Organism
        ├── Brain Adapter
        ├── Memory
        └── Life Trace
```

统一入口：

```bash
./scripts/run.sh up                       # 扫描 configs/environments/*.yaml 全部启动
./scripts/run.sh up --count 4             # 指定数量，超 safe_limit 则拒绝
./scripts/run.sh status                   # ENV / PID / STATUS / TICK / RSS 表
./scripts/run.sh logs env-01              # 单环境日志
./scripts/run.sh restart env-03           # 单环境重启（不牵动其他环境）
./scripts/run.sh down                     # 全部停止
./scripts/run.sh clean                    # 清理 runtime 目录
./scripts/run.sh batch --count 8          # 批量实验（独立 seed / 独立日志）
```

硬约束：

| 约束 | 口径 |
|---|---|
| **PID 管理** | `runs/runtime/<env>.pid`；停止前必须核对**是不是自己启动的** simulation 进程（cmdline 含 `simulation` 且含该 env-id），**禁止**按"CPU 高"或"是 Python"这类模糊条件杀进程 |
| **资源预算闸门** | 启动前读可用 RAM，按单环境 RSS 估算 safe_limit；`requested > safe_limit` 必须**拒绝**并打印估算值 |
| **日志分区** | `runs/environments/<env>/{process.log,metrics.jsonl,events.jsonl,snapshots/}` —— 绝不共用单一日志 |
| **配置外置** | `configs/environments/*.yaml`，自动发现；**配置不写死在 Python 里** |
| **进程隔离** | 一个环境崩了不牵连其他；单环境可单独 restart |
| **两种模式** | Fast（tick_interval=0、minimal 日志、无快照） / Debug（tick_interval>0、full 日志、周期快照） |

**脚本薄、逻辑厚**：`scripts/run.sh` 只做转发（`exec python -m simulation.launcher "$@"`），
**环境逻辑不得写在 shell 里** —— shell 里写逻辑无法单测，也无法保证确定性。

### Phase 0 验收 —— ✅ 全部达成

```
1. pytest 全过                     ✅ 259 passed（修前只收集 211，life 的 22 项没跑）
2. pyproject packages.find 加入 life*  ✅ 同时补了 numpy 依赖与 soft_environment
3. 记录基线 RSS / CPU / runs 体积   ✅ runs/baselines/rss_baseline.{json,md}
4. ldm/ 与 dataset_generator/ 零改动 ✅ 未改动
5. 冻结 life/ 为基线               ✅ runs/baselines/life-baseline-phase13/（非 git 仓库，
                                      用 sha256 清单 + 归档副本 + verify 实现，漂移检测已实测有效）
```

### Phase 1 验收 —— ✅ 观察模式达成

```
1. 五级阶梯声明完整                 ✅ NORMAL/WARNING/CRITICAL/EMERGENCY/HARD_LIMIT
2. 裁定要求的 7 项全部记录           ✅ cpu/rss/mem_available/swap/process_count/disk_used/disk_free
3. enforce=False 时零副作用          ✅ 单测守着（reading["enforced"] is False）
4. 不存在"杀任意进程"接口            ✅ 结构性单测 test_no_process_killing_api_exists
5. 阈值全部参数化                   ✅ Thresholds dataclass，26 项单测覆盖边界
```

**未达成（按裁定刻意不做）**：`THROTTLE` / `CLEANUP` / `SANDBOX_PROCESS_KILL` / `SIMULATION_PAUSE`
四种动作 —— 等基线确定后再打开 `enforce`。

### 各 Phase 验收要点

| Phase | 验收 |
|---|---|
| 1 | ✅ 已完成：五级阶梯 + 7 项记录 + `enforce=False` 零副作用 + 无杀进程接口 |
| 2 | 环境自己跑 10000 tick 不崩；达到上限时 spawn 被 reject 而非继续生成；**顺带实测 snapshot 体积**（Q8） |
| 3 | `life.OrganismState` 扩展视图可读；`hunger`/`stress` 是派生量、不产生第二真相源 |
| 4 | 同样环境、不同位置 → 不同 Observation；sensor_radius 生效 |
| 5 | `--brain rule` 能完整跑完一个生命体；batch 路径与单条路径结果一致 |
| 6 | 生物能寻找资源 / 移动 / 进食 / 休息 / 繁殖 |
| 7 | 1000 tick 内完整出现：出生 → 生存 → 进食 → 繁殖 → 子代 → 死亡 |
| 8 | 相同环境重复 100 次，第 100 次成功率 > 第 1 次（**行为指标，不是 loss**） |
| 9 | 32 organisms / 100 世代，记录 genealogy / genome 分布 / 生存统计 |
| 10 | 每级种群跑完且 peak_ram 曲线稳定才升下一级（依据 Q8 的 snapshot 实测，不是拍脑袋） |
| 11 | 压力↑ → EnvironmentEvent → 资源/进程变化 → Observation 变化 → 行为变化；**动作仍受 `enforce` 开关控制** |
| 12 | 训练 SEARCH/MOVE/EAT/REST/REPRODUCE 后放回 Simulation |
| 13 | 实验 A~E（见 §14.1） |

### 14.1 Phase 13 实验设计

```
A  有没有学习？        Learning OFF  vs  ON
B  有没有遗传适应？    Mutation OFF  vs  ON
C  压力改变种群结构？  low / medium / high pressure
D  脑容量影响生存？    Rule / 2k / 36k / 10M
E  学习与进化谁贡献大？No Learning+No Evo / Learning Only / Evo Only / Both
```

**四组东西必须能单独关闭**（否则实验没有可比性）：

```bash
--disable-learning  --disable-evolution  --disable-disturbance  --brain rule
```

---

## 15. 第一版规模与 MVP 验收

### 15.1 规模

```
Hard Environment
    VM 8 GB / Storage 80-100 GB

Soft Environment
    virtual process ≤ 64        (Phase 2a 实测：64 个进程时快照 28.3 KB)
    food            ≤ 128       (Phase 2a 实测：128 份食物时快照 16.6 KB)
    event queue     ≤ 10000     (Phase 2a 实测：状态收敛到平台，不线性增长)

Organism     1 ~ 32 —— **闸门是磁盘配额，不是内存**
             （Phase 2a 实测：population 1→32 时 RSS Δ 恒为 +0.2 MB；
               但 trajectory 从 142 KB 涨到 4.45 MB / 1000 tick，严格线性）
Brain        共享，**默认 2k ~ 36k**（10M 为可选上限探针）
Memory       每生物只存最近 N 条经验
Simulation   事件驱动 + batch inference
```

**Phase 2a 实测的磁盘推算**（单实验 100,000 tick）：

| population | trajectory | metrics | population | events | 合计 |
|---|---|---|---|---|---|
| 1 | 13.9 MB | 19.9 MB | 7.9 MB | 1.2 MB | **43 MB** |
| 16 | 222 MB | 19.9 MB | 8.1 MB | 1.2 MB | **252 MB** |
| 32 | 445 MB | 19.9 MB | 8.1 MB | 1.2 MB | **474 MB** |

⟹ 80–100 GB 磁盘够跑 **~200 次** 32-个体 / 100k-tick 实验。
但必须在 Phase 3 起给 trajectory 加**轮转 / 压缩 / 抽样**（见 Q9）。

### 15.2 MVP 完成标准（不是"代码写完了"）

必须自动跑出：

```
Tick 0    16 organisms born
Tick 50   food consumption
Tick 100  energy differentiation
Tick 200  first reproduction
Tick 300  Generation 1
Tick 500  some organisms die
Tick 1000 Generation 2+
Tick 5000 population / genome / behavior statistics
```

并产出：

```
population.jsonl  events.jsonl  organisms/*.jsonl
life_trace.jsonl  metrics.jsonl  snapshot/*.json
```

### 15.3 阶段二的真正目标

不是"模型越来越聪明"，而是：

> **种群是否开始出现稳定的行为差异。**

```
Group A: high exploration / high food acquisition / high death rate
Group B: low exploration  / low death rate / low reproduction
```

这才是进化实验开始有意义的信号。

### 15.4 阶段三才研究"涌现行为"

```
资源偏好？风险规避？探索策略？节能策略？繁殖策略差异？区域偏好？行为稳定性？
```

**这些都不能直接写进规则。** 否则那只是程序设计，不是演化。

---

## 16. 明确不做（第一阶段）

```
复杂神经进化          在线修改 Transformer 参数
多脑融合              复杂通信协议
复杂生态系统          复杂空间物理
真实互联网            真实任意主机命令执行
自动攻击真实系统      随机 kill 真实系统进程
```

---

## 17. 问题状态

### 17.1 已定案（2026-09-21，见 §0.1）

| # | 问题 | **裁定** | 影响面 |
|---|---|---|---|
| Q1 | `life/` 是冻结复用还是合并进 `organism/`？ | **冻结复用；不新建第二套 `organism/` + `evolution/`。** `life/` 管生命，LDM 管脑，Adapter 连接 | 已改：§0.1 / §2.2 / §5.2 / §8.1 |
| Q4 | 第一个里程碑是"能活"还是"能学"？ | **先"能活"**（Phase 1~7），学习在 Phase 8 | 排期已定 |
| Q5 | 硬环境的 Guest OS 发行版？ | **不预设**，以上机 RSS 实测为准 | §4.1 数字全部标记为占位 |
| — | `ldm/agent/scheduler.py` | 保留任务调度语义；新 tick 调度器用 `simulation/dispatcher.py` | §5.2 |
| — | LDM Brain 容量 | 保留 `decode_batch()`，**暂不改容量** | §10.2 |
| — | 8 GB RAM | **硬预算；Governor 优先级高于生态行为** | C1 / §10.1 |
| — | 80–100 GB 磁盘 | **硬预算；trajectory / checkpoint / snapshot 受配额控制** | §4.2 |

### 17.2 仍未定（不阻塞开工，但要尽早）

| # | 问题 | 我的建议 | 何时必须定 |
|---|---|---|---|
| Q2 | Digital Organism 的 fitness 用哪套？ | `life/fitness.py` 保持独立；**Adapter 层新写生存 fitness**，两者不混 | Phase 6（生命周期） |
| Q3 | Shared Brain 默认规模？ | **2k ~ 36k**（§7.1 依据是表达力饱和，与内存无关）；10M 作为探针 | Phase 5（接 Brain） |
| Q6 | `privilege_level` 是否第一版就建？ | **建字段、不建动作** —— root 是能力状态，不是按钮 | Phase 9 |
| Q7 | `ecosystem_budget_mb` 最终值？ | 首版 2048；**上机实测 RSS 后收敛** | 上机后立刻 |
| Q8 | snapshot 的粒度与体积？ | ✅ **已实测回答**（Phase 2a）：快照不是瓶颈（population=32 时仅 16.8 KB），**瓶颈是 trajectory 日志**（4.67 MB / 1000 tick）。见 §20.3 | 已定 |

### 17.3 Phase 2a 新发现，已裁定（2026-09-21）

| # | 问题 | 事实 | **裁定** |
|---|---|---|---|
| Q9 | trajectory 日志要不要默认降采样？ | 32 个体 × 100k tick ≈ **467 MB / 实验**，是快照的 277 倍 | **默认降采样。** 完整轨迹只在 debug / 需要时用 `--trajectory-full` 打开 |
| Q10 | `max_events=10000` 是否合理？ | 事件队列占快照的 ~90%（450 KB 里约 400 KB） | **事件移出 snapshot 主体。** snapshot 只保存**事件序号 / 游标**；恢复时由事件日志重放到指定位置 |

**Q9 落地口径**：默认 `trajectory_every = N`（N 待定，建议 10），
即每 N tick 才写一行 `life_trace`。降采样只影响**遥测**，不影响状态演化 ——
`life_trace` 不参与 `tick()`，也不进指纹。`--trajectory-full` 时行为与 2a 完全一致。

**Q10 落地口径**（**已核过安全性，见下**）：

```
snapshot  = { state_without_events, event_seq, rng_state }
```

`state.events` 是**只写日志**：`environment.tick()` 全流程没有任何一处读回它，
`resources.py` / `processes.py` / `pressure.py` 也都不读。
所以把它移出快照**不改变状态演化**，`restore` 的逐位一致仍然成立。

配套改动（必须同时做，否则会出问题）：

1. `SoftWorldState` 增加 **单调递增的 `event_seq`**（累计发出的事件总数，永不因 FIFO 丢弃而回退）；
2. `to_dict()` **同时排除 `events` 与 `event_seq`** —— 两者都是只写遥测，
   不参与状态演化，也就不该参与"两个状态是否等价"的判定；
3. 确定性验证的口径从"指纹相同"**加强**为"指纹相同 **且** `events.jsonl` 逐行相同" ——
   因为指纹不再覆盖事件，必须用日志文件补上这道检查（这是**加强**，不是放松）；
4. `events.jsonl` 成为事件的**唯一完整记录**（内存窗口只是最近 N 条）。

> ⚠️ 这条改动动的是 Phase 2a 刚证明的核心不变量，所以**单独一步做 + 单独复验**，
> 不与 2b-A 混在一起提交。
>
> ⚠️ **一个必然副作用**：2a 的 `to_dict()` 里**含事件窗口**，而 `fingerprint()`
> 建在 `to_dict()` 上 —— 所以 2a 的哈希输入里就包含事件内容。
> 把事件移出 `to_dict()` 后，指纹**值**必然改变。
> 这不是行为变化：把窗口按 2a 形状放回去，指纹精确回到 `91a91a7a3962493c`
> （实测见 §20.10）。

### 17.4 Phase 2b-B 裁定（2026-09-21 定案，避免悬空语义）

**裁定 B —— `life/host.py` 的 `restart_clears` 对应什么**

```text
SandboxProcess.expire()
      ↓
释放 CPU / RAM 占用
      ↓
更新环境资源预算
```

这就是 `restart_clears` 的**资源层语义**。

对照 `life/` 现状（已实读，不是推测）：

| `life/` 里的东西 | 实际行为 | Digital Organism 里的对应 |
|---|---|---|
| `HostConfig.restart_clears` (`life/config.py:85`) | 只 gate `host.py:132` 的 `restarts += 1` 与 `uptime = 0` | `SandboxProcess.expire()` 是否真的回收 |
| `host.py:132` 重启事件 | 发出 `event["restart"]=True` | 一次"批量回收 + 预算回补" |
| `env.py:89-93` 重启的后果 | 个体扣 `health` / `energy`（未持久化个体被清除） | **不迁移** —— 见下 |

**三条不能合并的边界：**

```
世界级 reset          ≠  restart_clears
    （整个世界回到 tick=0，是实验操作，不是宿主行为）

Organism death        ≠  Process expire
    （前者是生物生命周期事件，后者是软环境资源对象生命周期事件）
```

理由（只讲事实，不讲收益）：

- **`restart_clears` 只影响"资源是否回收"，不影响"谁死了"。** 在 `life/` 里重启的
  代价落在个体身上（扣 health/energy），在 Digital Organism 里宿主重启这个**概念
  本身不存在** —— 只有进程回收。把个体健康惩罚搬过来，等于凭空造一个没有来源的伤害。
- **`Organism death` 是生物侧状态转移**，由 `bridge/lifecycle.py`（Phase 3）管；
  `Process expire` 是环境侧对象回收，由 `soft_environment/processes.py` 管。
  两者各自触发、各自记账，**没有因果边**。一个生物可以活着而它所在的进程被回收
  （那它应当观测到资源压力上升）；一个进程可以活着而它承载的生物已死。
- **世界级 reset 是实验操作**（`./scripts/run.sh` 重开一局），
  由 launcher 实现，不进 `life/`，也不复用 `restart_clears`。

**2b-A 已经落地了这条裁定的一半**：`bridge/metabolism.py` 只认 `alive=True`
的进程，`alive=False` 或已从 dict 移除的进程**立即停止占用预算**。
这就是"释放 CPU/RAM → 更新环境预算"的投影侧实现。

### 17.5 VM 级 Runtime 裁定（2026-09-21 定案）

**Governor 不属于某一个环境，而属于整个 VM。**

```
VM
├── 1 个 Resource Governor        ← VM 级，唯一
├── 1 个 Environment Manager      ← VM 级，唯一
└── N 个独立 Soft Environment     ← 进程隔离
        ├── World / Food / Process
        ├── Organism Population
        ├── Brain Adapter
        ├── Memory
        └── Life Trace
```

理由（只讲事实）：如果每个 `env-*` 各自持有一个 Governor，那么
`env-01` 认为"还有 6 GB 可用"、`env-02` 也认为"还有 6 GB 可用"，
**N 个环境会把 8 GB 吃爆** —— 环境监测就失去意义。

因此 `soft_environment/governor.py` 的定位是**单实例、VM 级**；
软环境进程**不得**自己 new 一个 Governor 来读预算，只能从 Manager 领配额。

---

## 18. 最终形态

```
                    ┌──────────────────────┐
                    │    HARD ENVIRONMENT  │
                    │   VM 8GB / 80-100GB  │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │   SOFT ENVIRONMENT   │
                    │ Resource / Process   │
                    │ Pressure / Events    │
                    └──────────┬───────────┘
                               │ Sense
                    ┌──────────▼───────────┐
                    │   DIGITAL ORGANISM   │
                    │ Energy Health Hunger │
                    │ Stress Memory Genome │
                    └──────────┬───────────┘
                               │ Context
                    ┌──────────▼───────────┐
                    │  SHARED LDM BRAIN    │
                    │   State → Decision   │
                    └──────────┬───────────┘
                               │ Action
                    ┌──────────▼───────────┐
                    │   SOFT ENVIRONMENT   │
                    └──────────┬───────────┘
                               │ Observation
                        Learning → Reproduction → Generation N+1
```

**四组边界必须长期保持**：

```
Organism         ≠  Soft Environment
Soft Environment ≠  Hard Environment
Brain            ≠  Learning
Learning         ≠  Evolution
```

**最重要的一条**：

> **不要为了"像生命"而给程序堆很多规则。**
> 规则只负责：生命约束 / 环境约束 / 资源约束 / 生命周期约束。
> 至于怎么找食物、什么时候移动、什么时候休息、什么时候冒险、什么时候繁殖 ——
> **交给 LDM + Memory + Genome + Environment feedback。**
> 这样产生的行为才值得观察和研究。

---

## 19. 逐条审查：计划写得好、但代码实际做不到 / 没写清的地方

审查方法：不靠阅读猜测，**能实测的直接实测**（读代码 + 跑验证脚本）。

### 19.1 ✅ 已验证成立（有实测证据）

| 计划条目 | 验证方式 | 结果 |
|---|---|---|
| §10.2 批量推理 | `decode_batch()` 已存在（`ldm/model/decision_model.py:428`） | ✅ 无需新写推理路径 |
| §10.2 批量的收益 | 实测 batch 1/16/64 | ✅ 提速 **2.57×**，内存只多 80.8 MB |
| §10.4 快照 / 恢复 | `pickle.dumps(LifeEnv)` + 恢复后重跑 | ✅ **5.8 KB / 个体**，恢复后 fitness **完全一致**（确定性保持） |
| §8.5 ToolSpec 接入 | 读 `ldm/executor/validator.py` | ✅ Validator 是通用的，只有 `filesystem.read/list` 有硬编码检查，`organism.*` 走通用路径 |
| §8.1 生物极小 | 实测 `life` 模拟器 600 tick | ✅ 36 MB / 75 ms，完全不是瓶颈 |

### 19.2 ⚠️ 计划没写、但**必须做**的隐性工作量

| # | 问题 | 影响 |
|---|---|---|
| 1 | **软环境所有对象必须先注册成 `ldm.world.Entity`**。`Validator._check_target` 会 `state.get_entity(target_id)`，找不到就返回 `INVALID_TARGET`。所以 `food:17` / `proc:17` 必须先进 `StateManager`。计划 §8.5 只写了"接入 Validator"，**漏了这一层** | Phase 6 工作量 +1 |
| 2 | **需要新增 Entity 类型**（`food` / `sandbox_process`）。`Entity.type` 是自由字符串不校验（`ENTITY_TYPES` 只是常量元组），所以能加；但 `ENTITY_TYPES` 要补，否则按类型分支的下游代码会漏 | Phase 2 |
| 3 | **`stress_cost` 加不进 `life`**。§11.2 的代谢方程写了 `- stress_cost`，但 `life/organism.py::step()` 没有 stress 项，且 `life/` 已冻结。**只能在 bridge 层外挂**：`life.step()` 之后再追加一次能量扣减 | Phase 7，计划未写此约束 |
| 4 | **`decision_interval` 是全新概念**，`life/` 里没有。必须在 `simulation/dispatcher.py` 实现（每生物一个计时器） | Phase 5 |
| 5 | **虚拟进程池与 `life/host.py` 的资源模型没有现成接口**。`host.py` 的资源是 4 个归一化通道 + 1 个 `resource` 标量；§9.2 的 `resource_yield` 要接进去需要**一个映射层** —— 这是真正需要设计的部分，计划只写了目标 | Phase 2，**最大的未设计项** |
| 6 | **`inference_count` 无人统计**。§13 第五层要这个指标，但 Governor 只看资源、不看推理。需要 Brain adapter 自己计数 | Phase 5 |
| 7 | **尸体回流没有落点**。§11.4 要 "corpse → environment resource pool"，但 `host.py` 只有归一化 `resource` 标量，没有 pool | Phase 7 |
| 8 | **`life/host.py` 的 `restart_clears` 语义在 Digital Organism 里对应什么，未定义**。在 `life` 里它是"宿主重启清除非持久化个体"；在 Digital Organism 里可能是"环境扰动"，也可能该关掉。**需要裁定** | Phase 2 |

### 19.3 ❌ 计划里被实测推翻的估算

| 计划原文 | 实测 | 结论 |
|---|---|---|
| §4.2「快照 ~200 MB / 实验」 | `pickle(LifeEnv)` = **5.8 KB** | **高估约 50×**。磁盘压力在**日志与 checkpoint**，不在快照 |
| §6 表格「`life/host.py` → 宿主压力模拟器（pressure 上游）」 | `host.py` 的资源模型与 §9.2 的虚拟进程/食物系统**没有接口** | 不是"直接接上"，需要新写映射（见 19.2 #5） |

### 19.4 对排期的影响

**Phase 2 是风险最高的一环** —— 19.2 的 #5（虚拟进程 ↔ host 资源映射）与 #8（restart 语义）
都落在这里，而且都是**未设计**而非"未实现"。

建议 Phase 2 拆成两步：

```
Phase 2a  Soft Environment 骨架（food / process / event queue / 上限控制）
          + 实测 snapshot 体积（Q8）→ 定 population 阶梯
Phase 2b  host 资源 ↔ 软环境资源的映射层（先定接口，再实现）
```

**先做 2a，因为它能立刻回答 Q8（population 阶梯），且不依赖 2b 的设计。**

## 20. Phase 2a 交付与实测结论（✅ 已完成）

### 20.1 交付物

| 交付物 | 路径 |
|---|---|
| 状态对象（单一真相源） | `soft_environment/state.py` |
| 配置 | `soft_environment/config.py` |
| 事件 | `soft_environment/events.py` |
| 食物池 / 进程池 | `soft_environment/resources.py`、`processes.py` |
| 压力模型 | `soft_environment/pressure.py` |
| **软环境主体** | `soft_environment/environment.py` |
| **Entity 适配器（单向）** | `soft_environment/adapters/entity_adapter.py` |
| 时钟 / 快照存储 / 引擎 / CLI | `simulation/clock.py`、`snapshot.py`、`engine.py`、`cli.py` |
| 规模基线实验 | `runs/baselines/snapshot_baseline.{json,md}` + `snapshot_probe.py` |
| 单测 | 59 项新增（`soft_environment/tests/`、`simulation/tests/`） |

**全量测试：259 → 318 → 324 passed。**（+59 为 2a 新增，+6 为 `--splits` 多切分点）

### 20.2 验收结果

```
✅ python -m simulation.cli run --population 1 --ticks 1000
     启动 → 生成 Food/Process → tick → 压力更新 → 事件记录 → snapshot → 台账
     food 存活 70（创建 142 / 回收 72）　进程 存活 40（创建 116 / 回收 76）
     事件队列 461　压力 NORMAL　28317 tick/s　fingerprint 91a91a7a3962493c

✅ python -m simulation.cli verify --ticks 1000
     连续运行   fingerprint 91a91a7a3962493cc9ce77d8f4f2ac3b
     快照恢复   fingerprint 91a91a7a3962493cc9ce77d8f4f2ac3b
     MATCH —— 逐位一致

✅ python -m simulation.cli verify --ticks 1000 --splits 1,37,100,199,399,999
     6 个切分点全部 MATCH，fingerprint 恒为 91a91a7a3962493c
     （切分点越晚快照越大：1 tick 6.7 KB → 999 tick 30.9 KB）

✅ restore(seed=X, state=S) 与直接连续运行一致（多切分点均成立，见上）
✅ 容量上限生效（达到 max_food / max_processes 时 reject，不继续生成）
✅ 状态收敛到平台（长跑不线性增长）
✅ Validator 集成通过（注册 Entity 后 food:000017 校验通过；不注册则 INVALID_TARGET）
```

> ⚠️ 这里的 fingerprint `91a91a7a…` 是**修完 §20.4 状态增长缺陷之后**的值。
> 缺陷修复前为 `37eda72e…` —— 修缺陷必然改状态，指纹随之变化，属预期。

**性能**：~7200 tick/s（population=4）；population=32 时 0.148 ms/tick。

### 20.3 三条实测发现

**① 磁盘压力在 trajectory 日志，不在快照 —— 相差 277 倍**

```
population=32：trajectory 4.45 MB / 1000 tick   快照 16.4 KB
```

trajectory 与 population **严格线性**（每 4× population 精确 4×）；快照几乎不随
population 变（12.5 KB → 16.4 KB）。**推翻计划 §4.2 的原始估算顺序。**

**② population 阶梯的闸门是磁盘，不是内存**

全网格 125 个组合，RSS Δ 中位数**恒为 +0.2 MB**，与 population（1→32）无关。
这印证了 Phase 0 的结论：Brain 是共享固定成本，个体只是小 dict。

```
population 上限 = 磁盘配额 ÷ 单实验 trajectory 体积
```

**③ 事件队列占快照的约 90%**

空世界快照 5.1 KB；`max_events=10000` 填满后约 450 KB，其中事件队列约 400 KB。

> ✅ **已解决（Q10，见 §20.10）**：事件窗口移出快照后，同场景 **485 KB → 11.9 KB（-97.5%）**，
> `snapshot_bytes` 与 `max_events` 彻底解耦。

### 20.4 修掉的一个设计缺陷：状态线性增长

初版只把过期对象标 `alive=False` 而不移除，导致 `state.resources` **随 tick 线性增长**：

```
ticks= 1000   snapshot=  39.9 KB   food_total= 141  alive= 70
ticks=12000   snapshot= 377.3 KB   food_total=1374  alive= 66
```

按此推算，百万 tick 级长跑会堆到 ~31 MB 快照 × 20 份 = **620 MB**，
直接击穿 8 GB 内存预算与磁盘配额。

**修复**：回收即从状态移除，累计量用 `state.counters` / `state.reclaimed` 保留；
历史追溯由 `ldm` 状态库承担（`entity_adapter.sync` 已 upsert）。
修复后状态**收敛到 ~450 KB 平台**（24000 tick 后不再增长）。

> 这正是 Phase 2a 存在的意义：**先测出容器会不会漏，再往里放生物。**

### 20.5 §19 隐性工作量的处理情况

| §19 项 | 状态 |
|---|---|
| #1 软环境对象必须先注册成 Entity | ✅ 已实现，且有 Validator 集成测试证明 |
| #2 新增 Entity 类型 | ✅ 已加入 `ENTITY_TYPES`（实测该常量无人读取，零风险） |
| #7 尸体回流没有落点 | ✅ 已实现（回收 + `reclaimed` 计数） |
| 计划 §9.4「兼容 EnvironmentEvent」 | ❌ **做不到** —— 该类强制要求完整 `WorldState` payload。已改为轻量 `SoftEvent`，兼容口径是命名约定 |
| #5 资源映射（虚拟进程 ↔ `life/host.py`） | ✅ **2b-A 已落地**（`bridge/metabolism.py`，单向投影，24 项测试） |
| #8 `restart_clears` 语义 | ✅ **已裁定**（§17.4：资源层语义 = `SandboxProcess.expire()` 释放资源） |
| #3 `stress_cost` / #4 `decision_interval` / #6 `inference_count` | ⏳ 属 Phase 2b-B / 3 / 5 / 7 |

### 20.6 阶段入口条件

```
Phase 2b-A（资源投影 Bridge）
✅ 软环境骨架可运行、可快照、可确定性恢复
✅ 规模基线已实测 → population 阶梯有数据依据
✅ Entity 适配器已验证能被 ldm Validator 消费
✅ 虚拟进程池 ↔ life/host.py 的映射 —— 已裁定为「单向投影」并实现（§20.7）
✅ life/host.py 的 restart_clears —— 已裁定（§17.4）

Phase 2b-B（资源模型接通）入口条件
✅ 2b-A 的投影接进 soft_environment 的资源模型 —— 已交付为「两道闸门 + 预算口径单一真相源」（§20.8）
✅ Q9 trajectory 降采样落地 —— `EngineConfig.trajectory_every`（§20.9）
✅ Q10 事件移出 snapshot 落地 —— 含指纹口径调整 + 日志逐行比对（§20.10）

Phase 2c（VM 级 Runtime，原 2a.7~2a.10）
✅ Environment Manager（多实例、进程隔离）
✅ Launcher：up / down / restart / status / logs / clean / batch
✅ 每环境独立 PID / 日志 / snapshot / metrics / events
✅ 启动前资源预算闸门（拒绝超过 safe_limit 的请求）
✅ Governor 收敛为 VM 级单实例（§17.5）
```

### 20.7 Phase 2b-A 交付：资源投影 Bridge

**新增**：`bridge/__init__.py`（PEP 562 惰性导出）、`bridge/metabolism.py`、
`bridge/tests/test_metabolism.py`（**24 项测试**）。

**接口**（纯函数，输出 frozen dataclass）：

```python
available_budget(processes, cpu_budget, memory_budget) -> HostResourceProjection
project_process_load(processes) -> ProcessLoadProjection
default_budgets(cfg) -> (cpu_budget, memory_budget)      # 满池成本 = 预算
project_from_state(state, cfg=None, *, cpu_budget, memory_budget)  # 只读便捷入口
to_environment_pressure(proj) -> EnvironmentPressure      # 2b-B 预留接线口
```

**单位口径（2b-A 新定）**：`cpu_cost` / `memory_cost` 是抽象成本单位 **CU**，
不是 CPU% 也不是 MB。预算定义为 `max_processes × 单进程成本均值`，
于是"池满 → pressure = 1.0，池空 → pressure = 0.0"，数字自解释且不依赖真机参数。

**验收结果（4 项全过）**：

```
① 相同 process 集合 → 相同 projection          ✅ 含乱序等价
② process expire → projection 正确释放资源      ✅ 手工 expire + 真实 env 两条路径
③ bridge 不修改输入对象                        ✅ 逐字段比对 + state.fingerprint() 前后一致
④ snapshot / restore 后 projection 完全一致     ✅ 含"恢复后继续跑"的强口径
```

**边界（5 项全过）**：0 processes / 满池饱和 / `cpu_budget=0` / `memory_budget=0` / 超预算。
超预算时 `available_*` **归零而非取负**，但 `used_*` 保留原值让超量可见。

**关键不变量（实测）**：加完 bridge 之后，
`python -m simulation.cli verify --ticks 1000 --splits 1,500,999` 的
fingerprint 仍是 `91a91a7a3962493c`，与加 bridge **之前一字未变**；
`life/` 基线仍 `[CLEAN]`。**证明投影层确实零侵入。**

**测试总数**：324 → **348 passed**。

**一个实现细节值得记下**：`resource` 通道映射成 `max(cpu_ratio, memory_ratio)`，
而 `EnvironmentPressure.environment_pressure` 是 `mean(cpu, memory)` ——
两者**不相等**是有意的（均值答"整体多忙"，max 答"是否已卡住"），
已有测试锁住这个区分。但 bridge **不知道食物/能量稀缺度**，
所以它给的是**算力侧**稀缺度；真正的资源稀缺度须由软环境自己的资源模型填（2b-B）。

### 20.8 Phase 2b-B 交付：资源模型接通

**改动**：

| 文件 | 改动 |
|---|---|
| `soft_environment/config.py` | 新增 `cpu_budget` / `memory_budget` / `enforce_budget` 三个字段 + `budgets()`；新增模块级 `derive_budgets()` 作为**预算口径唯一真相源** |
| `soft_environment/processes.py` | `try_spawn()` 增加**第二道闸门**（预算闸门），默认关闭 |
| `bridge/metabolism.py` | `default_budgets()` 改为**委托** `derive_budgets()`（不重写公式）；新增 `resolve_budgets()` |
| `simulation/engine.py` | `metrics.jsonl` 增加 6 个投影字段 |
| `soft_environment/tests/test_budget.py` | 新增 **24 项测试** |

**两道闸门的分工**：

```
人头闸门  max_processes      —— 永远生效，Phase 2a 就有
预算闸门  cfg.enforce_budget  —— 默认关，Phase 2b-B 新增
```

预算闸门回答人头闸门答不了的问题：**池子没满，但贵的进程已经把 CU 预算吃光了。**

**默认零行为变更（硬证据）**：`enforce_budget=False` 时指纹仍是
`91a91a7a3962493c`，与 Phase 2a **一字未变** —— 因为预算检查整段被跳过、
不消耗任何 RNG。已有测试把这个指纹**硬编码为回归锁**。

**闸门实测（预算收紧 → 存活单调下降）**：

```
预算 cpu/mem        存活进程   创建   用量 cpu/mem       pressure
288.0 / 160.0          40      116    186.2 / 107.4      0.671   ← 默认（满池成本）
100.0 /  60.0          23       79     93.3 /  51.4      0.933
 48.0 /  30.0           9       39     33.5 /  22.2      0.740
 24.0 /  15.0           5       15     12.4 /  12.4      0.825
```

**关键发现：闸门是"天花板"而不是"越界检测"。** 打开后 `over_budget` **恒为 False** ——
因为它用成本区间**上界**预估、在抽 RNG **之前**判定，所以永远不会先生成再发现越界。
这样拒绝动作不推进 RNG 流，确定性不受影响（已有测试锁住）。

**一个必须如实说明的结论**：在**默认预算（满池成本）**下，这道闸门
**在 1000 tick 内从未触发** —— 因为人头上限（64）先绑住了，而池子实际在 40 附近震荡。
也就是说默认配置下它是**冗余安全网**，不是有效约束。
要让预算成为真正的生态约束，必须**显式调紧** `cpu_budget` / `memory_budget`。
这不是缺陷（安全网本来就该冗余），但**不能宣称"2b-B 改变了生态行为"** —— 它没有。

**没有做的事（刻意）**：**没有**用投影替换 `pressure.compute_simulated`。
两者口径不同（人头模型 vs 预算饱和模型），同一个池子算出 0.33 vs 0.67。
替换会改变所有实验的行为基线，属独立决策，**列为 Q11**（见 §17.6）。

**测试总数**：348 → **372 passed**。

### 17.6 Q11 已裁定（2026-09-21）

| # | 问题 | 事实 | 裁定 |
|---|---|---|---|
| Q11 | `pressure.compute_simulated` 要不要改用预算投影？ | 人头模型（`cpu_per_process × 进程数`）**完全不看 `cpu_cost`**；预算模型看。同一池子：0.33 vs 0.67 | **① 保留现状** —— 人头模型 = 既有生态压力模型；`bridge.metabolism` 的投影 = 资源预算 / 调度口径。两套**并存且命名不同**，投影**不接进** `compute_simulated` |

**① 的理由**：两者回答的不是同一个问题 —— 生态压力问"环境里有多挤"，
预算投影问"资源还剩多少"。混用会让压力曲线失去生态含义。

**允许但不默认**：`EXP-pressure-A/B/C`（人头 / 预算 / 加权）作为**独立实验**可做，
**不进入默认路径**。

### 20.9 Phase 2c 交付：VM 级 Runtime（多实例 + Launcher）

**新增**：

| 文件 | 职责 |
|---|---|
| `simulation/runtime.py` | PID 管理（三道核对）、状态心跳、原子写、预算闸门 |
| `simulation/config_loader.py` | `configs/environments/*.yaml` ↔ `EnvSpec` 翻译 + 往返 |
| `simulation/launcher.py` | Environment Manager：`up/down/restart/status/logs/clean/list/batch` |
| `configs/environments/{baseline,learning,evolution,stress}.yaml` | 配置外置，自动发现 |
| `scripts/run.sh` | **只做转发**（`exec python -m simulation.launcher "$@"`） |
| `.digital-organism-py` | 本机解释器指针（不进版本库） |
| `simulation/tests/test_runtime.py` | **38 项测试** |

**CLI 扩展**（`simulation/cli.py`）：`--config` / `--env-id` / `--tick-interval` /
`--status-file` / `--heartbeat-every` / `--ticks 0`（一直跑）/ `--splits`。

**实测（`./scripts/run.sh up`）**：

```
[manager] checking VM resources...
[manager] RAM available: 5447 MB  reserve: 700 MB  per-env: 90 MB
[manager] safe limit: 52
[manager] starting baseline  pid=13656
[manager] starting evolution  pid=5096
[manager] starting learning  pid=9476
[manager] starting stress   pid=1780
[manager] 4/4 environments started

ENV              PID  STATUS          TICK       RSS  LEVEL
baseline       13656  RUNNING        16200     30.8M  NORMAL
evolution       5096  RUNNING        14650     30.6M  NORMAL
learning        9476  RUNNING        16200     30.5M  NORMAL
stress          1780  RUNNING           40     28.0M  NORMAL

TOTAL RSS: 120 MB
```

**单环境实测 RSS ≈ 30 MB**，而启动闸门按 **90 MB** 估 —— 估算保守了 3 倍，
安全方向正确（宁可少起）。这条数据应该用来把 `DEFAULT_PER_ENV_MB` 调准。

**四条硬约束全部落地**：

```
✅ PID 管理：三道核对（活着 / cmdline 含 simulation+env_id / 创建时间一致）
             任何一道不过 → 拒绝停止；实测拒绝过一次陌生进程，且清掉陈旧 pid 文件
✅ 预算闸门：requested > safe_limit → 退出码 3 + 打印估算依据（实测拒绝过）
✅ 日志分区：runs/environments/<env>/{process.log,metrics.jsonl,events.jsonl,...}
✅ 配置外置：自动发现 4 个 YAML；未映射的键进 EnvSpec.unmapped 并打印，不静默吞
```

**Q9 落地**：`EngineConfig.trajectory_every`。**引擎默认 1**（自身契约不变，
单元测试不被静默改变），**Runtime 默认 10**（真实实验默认降采样）。
实测：400 tick / every 10 → `life_trace` 恰好 40 行 × 2 个体。

**踩到并修掉的 4 个真 bug**（都不是设计问题，是实现细节）：

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | **环境进程会莫名退出** | Windows 上 `os.replace` 在目标被 `status` 读取时抛 `WinError 5`，异常冒到 tick 循环顶层 | `atomic_write_text()` 带退避重试 + 兜底直写；**并把心跳写包在 try/except 里**（遥测绝不能有能力杀死实验） |
| 2 | `run.sh` 报 `No module named 'yaml'` | Git Bash 里 `python` / `python3` 都指向沙箱自带的解释器，没装项目依赖 | 解释器**能力探测**（真试 `import yaml, psutil`）+ 机器本地指针文件 `.digital-organism-py` |
| 3 | `up` 在自定义 `--envs-dir` 时崩 | `Path.relative_to()` 在路径不属于项目前缀时抛 `ValueError` | `_display()` 兜底返回绝对路径 |
| 4 | `process.log` 一直空 | 子进程 stdout 重定向到文件后 Python 切块缓冲 | 子进程加 `-u` + `PYTHONUNBUFFERED=1` |

**回归验证（三层改动叠加后）**：

```
410 passed（348 → 372 → 410）
life/ 基线 [CLEAN]，12 文件 sha256 全部匹配
python -m simulation.cli verify --ticks 1000 --splits 1,500,999
  → 指纹仍是 91a91a7a3962493c，与 Phase 2a 一字未变
```

**一个必须如实说明的代价**：2b-B 往 `metrics.jsonl` 加了 6 个投影字段，
**该台账从 204 KB/1000tick 涨到 353 KB/1000tick（+73%）**。
在 population=1 时，`metrics` 已**超过 `life_trace`**（143 KB）成为最大台账；
population=32 时 `life_trace`（4590 KB）仍占绝对主导。
按 100k tick 推算，单环境 metrics ≈ 35 MB，8 个环境 ≈ 283 MB —— 仍在 80–100 GB 预算内，
但这是**净增的开销**，如果不想要，可以改成每 N tick 才记一次投影。

**没有做的事**：**没有**把投影接进 `pressure.compute_simulated`（见 Q11）。

---

### 20.10 Q10 交付：事件日志脱离快照

**目标（用户口径）**：不改变行为、不改变 RNG、只降低 snapshot 体积。

#### 交付物

| 项 | 位置 |
|---|---|
| 单调事件序号 `event_seq` | `soft_environment/state.py` |
| 事件窗口不进 pickle（`__getstate__` / `__setstate__`） | 同上 |
| `to_dict()` 排除 `events` + `event_seq` | 同上 |
| `append_event()` 入队时盖 `seq` | `soft_environment/events.py` |
| 落盘游标改用 `seq`（顺带修掉一个静默丢日志的真 bug） | `simulation/engine.py` |
| `replay_events()` 按需把窗口填回 | 同上 |
| `verify_restore()` 双重判据（指纹 + 日志逐行） | 同上 |
| Q10 测试 20 项 | `simulation/tests/test_event_log.py` |

#### 快照体积 —— 这是 Q10 的全部收益

窗口填满（`max_events=10000`，seed=0，population=1，跑到 24000 tick）：

```
2a 视图（含事件窗口）    485.3 KB
Q10 后（不含事件）        11.9 KB        ← 降 97.5%
```

125 组规模网格（`runs/baselines/snapshot_baseline_q10.{json,md}`）：

```
快照总和   2,024,921 B → 1,139,018 B      （-43.8%）
单组最大      32,189 B →    14,492 B
Δ 与事件条数严格成正比（≈ 30–40 B / 条）
```

**结论：`snapshot_bytes` 从此与 `max_events` 解耦。** 事件体积有了唯一来源
（`events.jsonl`），可以独立轮转 / 压缩 / 抽样。

#### ⚠️ 指纹必然改变 —— 已证明是纯表示层

| | 值 |
|---|---|
| Q10 前（事件窗口参与哈希） | `91a91a7a3962493c` |
| Q10 后（世界状态指纹） | `0ff1fbf5df5c9fdf` |

**证据**：把事件窗口按 2a 形状放回 `to_dict()`（剥掉 Q10 新增的 `seq`），
指纹**精确**回到 `91a91a7a3962493c` —— 世界状态与 RNG 与 2a 逐位相同。
锁在 `test_budget.py::test_q10_does_not_change_the_simulation`。

附带发现：2a 的 `state_bytes` 一直在度量**事件**而不是状态
（pop=1 / food=128 / proc=64：46116 → 12048 B）。

#### 顺带修掉的一个真 bug：事件日志静默停止

旧实现用 `len(state.events)` 当落盘游标。队列是**有界 FIFO**，填满后长度
恒为 `max_events`，于是 `state.events[cursor:]` 永远为空 —— **日志静默停止记录**。
实测 `max_events=200` 跑 3000 tick 只写 200 行，最后一条停在 tick 394，
之后 2600 tick 全丢。

修法：`append_event()` 给每条事件盖单调 `seq`，游标改用 `st.event_seq`。
回归测试 `test_event_log.py::test_event_log_is_complete_past_max_events`。

> 这个 bug 必须在 Q10 **之前**修 —— Q10 的前提是"`events.jsonl` 是事件的唯一完整记录"。

#### 验收

```
429 passed（410 → 429；新增 20 项 Q10 测试 + 1 项指纹证据测试）
life/ 基线 [CLEAN]，12 文件 sha256 全部匹配
python -m simulation.cli verify --ticks 1000                        → MATCH
python -m simulation.cli verify --ticks 1000 --splits 1,37,...,999  → 6 个切分点全部一致
```

#### 如实说明两点

1. **指纹值确实变了。** 验收口径写的"不改变 2a fingerprint"与"事件移出快照"
   **不可兼得** —— 因为 2a 的指纹输入里就含事件窗口。
   已用实测证明是纯表示层变化，并把旧值作为独立断言锁住
   （`PHASE_2A_LEGACY_FINGERPRINT`）。
2. **零事件组合的快照反而 +52 B**（`event_seq` 字段进了 pickle）。
   在 11 KB 量级下可忽略。

---

### 20.11 Phase 3.1 交付：生物实体适配

**目标**：`life.OrganismState → OrganismRecord → ldm.world.Entity`，
让 `Validator` 能解析生物目标，而 Entity 不成为第二真相源。

#### 三条方向纪律（本阶段定案）

```
life.OrganismState  ──▶  OrganismRecord  ──▶  ldm.world.Entity
     权威语义                 存储形式               协议投影
```

- `life.OrganismState` 是权威语义，`life/` 冻结不重写；
- `OrganismRecord` 是**无损存储形式** —— `soft_environment` 不能 import `life`，
  但快照必须覆盖生物状态；
- `Entity` 只是投影，`attributes` 是**快照副本**，绝不反过来驱动生物。

#### ID 约定（organism 刻意例外）

```
food_000017  → food:000017               <type>:<计数器>
proc_000003  → sandbox_process:000003    <type>:<计数器>
org_000001   → organism:org_000001       **完整 id**
```

organism 用完整 id：它会原样出现在 `Decision.target_id` 与 `life_trace` 里，
一个身份字符串贯穿整条生物路径，少一次转换、少一处歧义。

⚠️ `soft_environment/adapters/entity_adapter.py` 必然有一份**重复实现**
（它不能 import `bridge`）。两条路径必须给出**逐字节相同**的 Entity ——
`bridge/tests/test_organism.py::test_two_entity_paths_agree` 钉住。

#### 字段映射

`OrganismRecord` 扩成 `life.OrganismState` 的无损形式（12 ↔ 12）。
唯一的改名：`life.OrganismState.risk` ↔ `OrganismRecord.stress`。
防漏测试 `test_every_life_field_is_mapped` —— `life` 以后加字段会挂。

| 文件 | 内容 |
|---|---|
| `bridge/organism.py` | 新增（本阶段交付） |
| `soft_environment/state.py` | `OrganismRecord` 补齐 7 字段 |
| `soft_environment/adapters/entity_adapter.py` | organism 分支改用完整 id |
| `bridge/tests/test_organism.py` | 18 项 |

#### 一条口径修正（用户裁定，已写进测试）

> "第 2 条不要理解成'每增加一个 organism 后指纹还必须完全等于单纯 Soft Environment'。
> 正确口径是：**Phase 3 不得改变'无 organism 场景'的既有基线。**"

扩展 `OrganismRecord` 必然改变 **population≥1** 的指纹（生物状态变多了）。
跨阶段回归锚点一律改用 **population=0**（`_create_organism` 从不被调用，
`to_dict()` 与 2a/Q10 逐字节一致）：

```
population=0 基线        54e7f83aa72039a0   ← Phase 3 的跨阶段锁
无 organism 2a 视图      363c64f3d668156d
```

---

### 20.12 Phase 3.2 交付：生物传感器

**目标**：`SoftWorldState + OrganismState → OrganismObservation → DecisionContext`，
且**不把整个世界塞给 Brain**。

#### 观测形状（对齐 §9.5）

```json
{
  "self":        {"energy": 62.0, "health": 100.0, "hunger": 0.38,
                  "stress": 0.1461, "age": 30, "location": "zone_01"},
  "environment": {"cpu_pressure": 0.1311, "memory_pressure": 0.2728,
                  "resource_pressure": 0.8438, "level": "WARNING",
                  "food_count": 21, "process_count": 10, "tick": 30},
  "nearby":      {"food_count": 3, "process_count": 0,
                  "location_count": 1, "food_energy": 56.024}
}
```

`self` 6 项 / `environment` 7 项 / `nearby` 4 项，全部是标量，
**`nearby` 不给 id 列表** —— id 属于 `state.entities`，
在观测里重复一遍只会让"观测"和"实体列表"两个来源漂移。

#### 三条本阶段定案的裁定

**① `nearby` 的空间拓扑缺口（如实说明）**

§9.5 设想的 `sensor_radius = 5` 是**二维空间**里的半径。但软环境的 `location`
是**纯标签，没有距离概念**（`config.py` 的 `DEFAULT_LOCATIONS` 注释）。
所以：

```
radius <= 0（默认）   同 zone。不引入任何新世界规则。
radius >  0          把 cfg.locations 当**环**，取环距离 <= radius。
                     ⚠️ 替身，不是真拓扑。radius>0 时**必须**显式传 locations，
                     否则 ValueError —— 刻意不做"静默退回同 zone"
                     （那会让"视野受限"变成一个看不见的空操作）。
```

8 个 zone 的环上 `radius>=4` 就覆盖全表（`radius=5` 是个空操作）——
这也说明**默认值必须是 0，不是 5**。

**② `location` 实体是 sensor 合成的，`entity_adapter` 不认识**

`Validator._check_target` 靠 `StateManager.get_entity(target_id)` 解析目标。
`food:` / `sandbox_process:` / `organism:` 都由 `entity_adapter` 写进状态库，
但 **zone 不是软环境对象**，所以 `location:zone_03` 只有 sensor 认识。

→ **3.4 必办项**：视野内的 zone 也必须 upsert 进状态库，
否则 `organism.move` 的 target 一律被判 `INVALID_TARGET`。
`test_location_entities_are_not_yet_known_to_the_adapter` 记录这条缺口。

**③ `SelfView` 字段名用 `self_view`，JSON 键仍是 `"self"`**

`dataclasses` 在字段名为 `self` 时会把 `__init__` 首参改名成
`__dataclass_self__`（CPython 实现细节，非文档化行为）。不依赖它。

#### 视野受限是**可测的不变量**，不是口号

```
test_context_carries_no_world_containers
    state 里不得出现 resources / sandbox_processes / organisms /
    events / pressure / counters / reclaimed / event_seq

test_entity_count_is_far_below_world_object_count
    视野实体数 < 世界对象数（跑 120 tick 的实世界）
```

#### 交付物

| 文件 | 内容 |
|---|---|
| `bridge/sensor.py` | 新增（本阶段交付）：3 个观测块 + 3 个纯函数 |
| `bridge/__init__.py` | 惰性导出 5 个新名字（仍不拉起 torch / soft_environment / life） |
| `bridge/tests/test_sensor.py` | 32 项 |

三个纯函数：

```
observe(state, rec, *, radius=0, locations=None) -> OrganismObservation
visible_entities(state, obs) -> list[dict]        视野 → 数据集格式实体
to_decision_context(obs, entities, *, tools, ...) -> dict
```

`to_decision_context()` 刻意产出**数据集格式**（`state.entities` 是 list）——
`entities_from_state()` 优先读它，`_is_dataset_context()` 也用它区分格式，
训练数据（`data_v2/train.jsonl`）就是这个形状。
`visible_entities()` **不含个体自己**：自身状态已在 `observation["self"]` 里，
再放一个 `organism:` 实体只会给 target 头多一个永远不该选的目标。

#### 验收

```
477 passed（445 → 477；新增 32 项）
life/ 基线 [CLEAN]
verify --ticks 1000                        → MATCH（population=1 指纹 2ed0f1b022639af5）
verify --ticks 1000 --splits 1,37,...,999  → 6 个切分点全部一致
import bridge 仍不拉起 torch / soft_environment / life
```

观测**不消耗 RNG、不改状态** —— `test_observe_does_not_change_the_fingerprint`
用指纹锁住；指纹含 RNG state，所以这条同时证明"多看一眼不改变未来"。

---

### 20.13 Phase 3.3 交付：HostState Bridge（含确定性派生 jitter）

> **编号变更**：原计划的 3.3 是 Action Adapter。用户 2026-09-21 把
> **3.3 改成 HostState Bridge**，因为它要解决的是 §19.2 #5 那个
> "最大未设计项"（软环境资源模型 ↔ `life/host.py` 的 4 通道模型），
> 而动作层依赖它（`life.Organism.step()` 必须先拿到一个 `HostState`）。
> Action Adapter 顺延为 3.4。

**目标**：合成一个 `life.HostState`，让 `life.Organism.step(st, behavior, host)`
能直接吃 —— 但**不把 `HostSim` 引进来**（§17.4 已裁定宿主重启概念不存在）。

```
SoftWorldState
      │
      ├──▶ bridge.metabolism.project_from_state ──▶ HostResourceProjection
      │                                                    │
      ▼                                                    ▼
 EnvironmentPressure  ────▶  project_host_state()  ────▶  life.HostState
                                        ▲
                        derive_jitter() ─┘   ← 确定性派生，不碰 RNG
```

#### 裁定一：jitter 走"独立、确定性的派生噪声"（用户 2026-09-21 定案）

三条路里选第三条：

```
❌ 用 SoftEnvironment._rng 做 jitter
   → RNG state 变 → 后续 food/process 随机流变 → 整条轨迹变
   → 砸掉 3.2 刚证明的「observe() 不改变未来」

❌ 完全去掉 jitter
   → HostState 变成过度理想化的确定函数，生物能精确预测环境，适应行为失去意义

✅ jitter = stable(seed, tick, organism_id, channel) 的纯函数
```

```
HostState = SoftEnvironment 投影  +  确定性派生 jitter
```

**两个收益**：
① 零侵入（不消耗 RNG、不改状态，指纹纹丝不动）；
② `jitter_amplitude ∈ {0, 0.02, 0.05}` 可直接当实验变量，
   换 amplitude **不会**让 food/process 的轨迹变。

**jitter 只作用于观测，不作用于真实环境**（红线）：

```
真实 Soft Environment
├── actual cpu pressure = 0.60      ← 真值，jitter 不碰
└── organism observation → 0.60 + jitter
```

否则一个生物的观察行为会改变另一个生物看到的环境 → 隐式耦合。

#### 实现要点：为什么必须是 `blake2b` 而不是 `hash()`

Python 对 `str` 的 `hash()` **每个进程加盐**（`PYTHONHASHSEED`）。
用它做噪声，"`restore` 后继续跑"与"连续跑"会得到不同的环境观测 ——
正好破坏 Phase 2a 立下的那条不变量。

```python
key = f"{seed}|{tick}|{organism_id}|{channel}".encode("utf-8")
unit = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") / 2**64
jitter = round((unit * 2.0 - 1.0) * amplitude, 6)          # ∈ [-amp, +amp]
```

有**跨进程**测试锁着（含显式换 `PYTHONHASHSEED`），能抓到任何退回 `hash()` 的改动。

**默认 `jitter_amplitude = 0.0`（真值），不是 0.02。**
默认带噪声会让"想拿真值"的调用方**静默**拿到抖动值 —— 那是个不会报错的错。
推荐值放在 `DEFAULT_JITTER_AMPLITUDE = 0.02`，由调用方显式传。
检测累积用 `truth_host_state()`（有名字，免得被误改成带噪声的那份）。

#### 裁定二：`suspicion` 住在个体上

`life` 是 **1 宿主 ↔ 1 个体**（`LifeEnv` docstring 原文："单个体、单宿主"）。
所以"宿主对这个个体的怀疑度"在 Digital Organism 里是**个体侧状态**，
落在新增的 `OrganismRecord.suspicion`（默认 `0.12` = `HostConfig.suspicion_start`）。

它不是 `life.OrganismState` 的字段 —— 它对应 `life.HostState.suspicion`。
于是 `OrganismRecord` 是 `life.OrganismState` 的**超集**：

```
life.OrganismState 的 12 个字段        （无损存储，3.1）
+ 软环境独有：id / generation / location / hunger
+ 宿主侧每-个体量：suspicion             （3.3）
```

`to_life_state()` / `write_back()` **刻意不碰它**（不是漏了）——
推进它的是 `update_suspicion()`，`life/host.py:123-129` 的**逐字移植**
（去掉 regime 切换与重启，那两个在 Digital Organism 里没有对应概念）。
有测试把它与真实 `life.HostSim.step()` 的输出**逐位比对**。

#### 裁定三：通道映射 v1（§19.2 #5 的落地）

`life.HostState` 要 4 个归一化资源通道 + `monitor`，软环境只有 3 个维度。
两套模型是**独立设计**的，所以这必然是一次设计选择，不是"接上"。

| `HostState` | 来源 | 理由 |
|---|---|---|
| `cpu_free` | `1 - proj.cpu_ratio` | 算力：进程池 **CU** 占用（2b-A） |
| `mem_free` | `1 - proj.memory_ratio` | 内存：进程池 **CU** 占用 |
| `disk_free` | `1 - pressure.resource_scarcity` | 存量/储备：软环境里"有多少存货" = 食物丰度 |
| `net_free` | `1 - pressure.memory` | 交互余量：人头内存压力 ↑ → 可承载交互 ↓ |
| `monitor` | `pressure.cpu` | **软环境自己就拿 `pressure.cpu` 当唯一压力信号**（`resources.pressure_multiplier`） |
| `suspicion` | `OrganismRecord.suspicion` | 见裁定二 |
| `tick` / `uptime` | `state.tick` | 见下 |
| `restarts` | `state.reclaimed["proc"]` | §17.4 裁定：宿主"重启" = `SandboxProcess.expire()` |
| `regime_name` | `pressure.level` | 仅日志用，不进观测（与 `life` 一致） |

`uptime == tick`：§17.4 已裁定没有宿主重启概念，`restarts` 与 `uptime`
**没有因果边**（原文），保留两字段只为让 `life.OrganismState.vector()` 不缺输入。

⚠️ **`cpu_free` 与 `monitor` 来自两套不同口径**（CU 占用 vs 人头压力）。
2b-A 写过"两者口径不同、不得混用" —— 这里**不是混用**：它们是两个**不同语义**
的槽位（"还剩多少算力" vs "世界多盯着我"），各自取最合适的口径。显式写下来，
否则以后会被误读。

#### ⚠️ 实测：`monitor ← pressure.cpu` 让检测变成**悬崖而不是梯度**

`update_suspicion` 的累积条件是 `monitor·(activity+risk)·k > (1-monitor)·decay`，
代入 `k=0.020` / `decay=0.010`：

```
累积阈值：(activity + risk) > (1 - monitor) / (2·monitor)
```

实测 `monitor ∈ [0.125, 0.347]`（mean **0.263**，3000 tick 采样），于是：

| 行为风格 | activity + risk | 1000 tick 后 `suspicion` |
|---|---|---|
| 激进 `consume`（无适应） | 1.80 | **1.5000 → DETECTED**（855 tick 触发） |
| 激进 `consume`（`adaptation=1`，evasion 0.45） | 1.80 | **0.0000** |
| 中庸 `balanced` | 0.65 | 0.0000 |
| 潜伏 `hide` | 0.05 | 0.0000 |

也就是说：**只有"最激进且完全不适应"的个体才会被检测**，
其余一律衰减到 0，没有中间地带。

根因不是逻辑错，是**尺度错配**：`life` 的 `monitor` 在 HUNTED regime 会到 **0.85**
（那里连已适应的个体也会累积），而软环境的 `pressure.cpu` 上界约 **0.46**，
常态 0.26 —— 恰好落在 `life` 的 CALM / ABUNDANT 带里。
**软环境没有 regime 切换，所以没有 HUNTED 那种突发。**

要把它变成梯度，只有两条路，都**不属于 3.3**：

1. 给 `monitor` 加一个显式缩放（属于**新造尺度**，会掩盖"两套模型没有对应维度"这个事实）；
2. 用**真实环境事件**驱动 HUNTED 式突发 —— `CPU_PRESSURE_RISE` /
   `ENVIRONMENT_DISTURBANCE` 事件已经在 `soft_environment/events.py` 里了。
   **推荐这条**：它是有来源的压力，不是编出来的。

`monitor ← pressure.memory`（均值 0.43，阈值降到 0.67）能给出梯度，
但**语义更弱**（"内存占用"不像"检测强度"）。**3.3 取忠实口径，把尺度问题如实留出。**

#### 交付物

| 文件 | 内容 |
|---|---|
| `bridge/host.py` | 新增：`derive_jitter` / `project_host_state` / `truth_host_state` / `update_suspicion` |
| `soft_environment/state.py` | `OrganismRecord` 新增 `suspicion`（+ 字段对应表补一行） |
| `bridge/organism.py` | `to_life_state` docstring 说明 `suspicion` 为何不在这里 |
| `bridge/__init__.py` | 惰性导出 7 个新名字（仍不拉起 torch / life） |
| `bridge/tests/test_host.py` | 38 项 |

#### 验收

```
515 passed（477 → 515；新增 38 项）
life/ 基线 [CLEAN]，12 文件 sha256 全匹配
verify --ticks 1000                        → MATCH（population=1 指纹 45949d30a98f0e3b）
verify --ticks 1000 --splits 1,37,...,999  → 6 个切分点全部一致
population=0 基线                           → 54e7f83aa72039a0（未变）
import bridge 仍不拉起 torch / life
```

用户点名的 7 条测试全部落地（原名）：

```
test_same_input_same_jitter / test_different_tick_changes_jitter /
test_different_organism_changes_jitter / test_jitter_within_amplitude /
test_jitter_does_not_change_environment_state /
test_jitter_does_not_consume_environment_rng / test_restore_reproduces_same_jitter
```

外加两条**更强**的口径：

```
test_projection_does_not_change_what_happens_next
    每 tick 投影 + 再跑 100 tick，指纹与不投影的世界一致

test_amplitude_is_an_experiment_variable_not_a_world_change
    换 amplitude 后继续跑，指纹与参照世界一致（用户要的那个性质）
```

---

### 20.14 Phase 3.4 交付：Action Adapter（第一条真正闭环）

**目标**（用户 2026-09-21 锁定的四件事，不多不少）：

```
3.4.1 Zone Entity      organism.move → target=location:zone_x → StateManager → Entity 必须存在
3.4.2 Action Mapping   search / move / eat / rest 接进现有 ToolRegistry → Validator → Executor
3.4.3 suspicion 写回   必须用 truth monitor，不能用 jittered monitor
3.4.4 第一条闭环        population=1 / 无学习 / 无进化 / 无繁殖，跑 1000 tick
```

**完成标志**（用户原话）：不是"4 个工具注册成功"，而是
"一个 organism 的 Action 真正穿过 `Validator → Executor → SoftEnvironment`，
再返回 Observation，并且全链路可恢复"。

---

#### 3.4.1 Zone Entity：`bridge/zones.py`

`Validator._check_target` 走 `StateManager.get_entity(target_id)`，
而 **zone 不是软环境对象**（只是 `SoftEnvConfig.locations` 里的一个字符串标签），
所以 3.2 结束时 `organism.move` 永远 `INVALID_TARGET`。

```
food: / sandbox_process: / organism:   → entity_adapter 写进状态库
location:                              → 没有人写 ← 3.4.1 补的就是这一环
```

**ID 不重新发明**：沿用 3.2 `sensor.py` 已经在用的 `f"location:{zone}"`，
并把 `zones.py` 变成它的**唯一真相源**（`sensor.py` 改为 import 它）。
有一条**源码级测试**禁止 `bridge/` 里别处用 f-string 重建这个前缀 ——
"不要重新发明 ID" 不能只靠自觉。

**去掉 `current`**（3.2 的 `visible_entities()` 曾给它加 `"current": bool`）：

1. 它是**观察者相对**的属性。多个个体看同一个 zone 会给出不同的 `current`，
   而状态库里一个 id 只能有一份 `Entity` → 每 tick 按每个个体重写就是 N 次 upsert 的 churn；
2. 信息没丢 —— `observation["self"]["location"]` 已经说了"我在哪个 zone"。

**分工**：`entity_adapter` 不能 import `bridge`（依赖铁律），所以它管
`food` / `sandbox_process` / `organism`；zone 只在 `bridge/zones.py`。
两者写同一个 `StateManager`，id 前缀不同，互不覆盖（有测试锁）。

---

#### 3.4.2 Action Mapping：`bridge/actions.py`

**4 个动作 ↔ `life` 的 7 个行为不是一一对应** —— 这是一次明确的设计选择：

| organism 动作 | `life` 行为 | 为什么是它 |
|---|---|---|
| `organism.search` | `adapt` | 探索 = 花能量提升认知（`knowledge` ↑ → 后续 `consume` 收益 ↑） |
| `organism.move` | `hide` | **`life` 没有 move**。取最接近的"低活动 + 降暴露"，世界侧再加换 zone |
| `organism.eat` | `consume` | 获取资源 |
| `organism.rest` | ~~`recover`~~ → `idle` | **已按裁定 3 改为 `idle`**（2026-09-21）。`recover` 是"能量大耗换健康大补"，**不是休息** |
| `organism.reproduce` | `replicate` | **规格已写，但不注册** → 天然 `TOOL_NOT_FOUND` |

⚠️ **`posture` 在 3.4 里恒为 `balanced`** —— 切换姿态的 `change_strategy`
没有动作入口。要让姿态可切换，需要一个 `organism.posture` 动作
（或把 `change_strategy` 并进某个动作）。**这是 3.4 之后要裁定的，不是疏漏。**

##### 关键约束：`handler(**arguments)` 拿不到 `target_id`

`ToolExecutor.execute()` 调的是 `handler(**arguments)`，而 `Decision.target_id`
**不在 arguments 里**。所以 bridge 侧做一次实例化：

```
模型输出   Decision(tool_id="organism.eat", target_id="food:000017")
                    ↓  bridge.actions.instantiate_arguments()
handler    handler(target="food:000017")
```

这与 LDM 自己的运行时约定一致（`TorchDecisionModel._instantiate_arguments()`
在做的同一件事），`target` 的值统一是 **Entity id**，不是软环境对象 id。

只有声明了 `target` 参数的工具才产出参数 —— 因为 `Validator._check_params`
**拒绝未声明的参数**（多给一个键就是 `INVALID_PARAMS`）。

##### 效果在 handler 里应用，不在 bridge 事后应用

否则 Executor 就是装饰性的，而 3.4 的验收线恰恰是"动作真的穿过 Executor"。
handler 的纪律是**先检查、再一次性应用** —— 检查全过才动状态，抛异常不留半成品。

##### `TARGET_TYPE_BY_TOOL` 的纯加法修改（`ldm/model/decision_model.py`）

```python
"organism.move": ("location",),
"organism.eat":  ("food",),
```

旧 4 条一字未动。`search` / `rest` / `reproduce` **刻意不列** ——
`decode_batch` 里 `allowed = []` ⇒ target 掩成全空 ⇒ 模型永远不会给它们选目标。
有测试锁住"只加了这两条"。

---

#### 3.4.3 suspicion 写回：用真值 monitor

```
真实环境 ──▶ truth monitor ──▶ suspicion 状态更新      （advance_suspicion）
真实环境 ──▶ jitter        ──▶ 只进 Observation        （bridge/host.py）
```

**不能用 jittered monitor** —— 否则同一个世界仅仅因为"看见世界时的噪声"不同，
就会改变生物的真实生命周期。那是错误的因果关系。

同理，`life.Organism.step()` 吃的 `HostState` 也取 `truth_host_state()` ——
动作的物理不该取决于观察噪声。

测试有两半：前半证明用的是真值，后半证明"用 jittered 会不一样" ——
否则那个断言是空转的（jitter 恰好为 0 时它也会过）。

---

#### 3.4.4 闭环 Runtime：`bridge/loop.py`

```
env.tick()                                    世界推进（**唯一消耗 RNG 的地方**）
      ↓
observe() → Observation                       生物看世界
      ↓
visible_entities() → StateManager             视野 → Entity（含 zone）
      ↓
to_decision_context() → DecisionContext       数据集格式
      ↓
policy(context) → Decision                    决策（3.4 用确定性小策略）
      ↓
Validator.validate()                          工具 / 参数 / 权限 / 目标
      ↓
ToolExecutor.execute() → handler → SoftWorldState    效果真正落到软环境
      ↓
advance_suspicion()（真值 monitor）            检测累积
      ↓
check_and_apply_death()                       死亡判定
      ↓
history.append() → next tick
```

`survive_policy()` 是**确定性规则策略**（无 RNG、无学习、无状态），
按"饿 → 吃 / 伤 → 歇 / 危险 → 挪 / 否则探索"排序。
它的作用是让闭环**能自己跑起来**，不是"智能"。
Phase 4 用 LDM 换掉它时只需换 `policy` 参数，其余管线不动。

**`step()` 拆成 `env.tick()` + `_step_organism()`** 是为了可测：
`env.tick()` 是唯一消耗 RNG 的地方，`_step_organism()` 整条链一个随机数都不碰。
混在一起测不出"生物路径不消耗 RNG"（`env.tick()` 自己就在动 RNG）。

---

#### ⚠️ 本次发现并修复的两个真问题

##### 问题一：`organism.act` 权限被静默吞掉

`ldm/tools/capability.py::normalize_permissions()` 会**丢弃不在
`ALL_PERMISSIONS` 白名单里的标签**。第一次实现时 `"organism.act"` 不在白名单里，
于是：

```
Validator(registry, ("organism.act",), mgr)
      ↓ normalize_permissions
granted = set()                       ← 静默变成空集
      ↓
4 个动作**全部** PERMISSION_DENIED     ← 而且没有任何报错提示
```

**修法**：在 `capability.py` 里加 `PERM_ORGANISM_ACT = "organism.act"`
并纳入 `ALL_PERMISSIONS`（纯加法：没有任何既有 ToolSpec 声明它，行为零变化）。

**为什么不复用 `execute`**：语义不同 —— `execute` 在本仓库指"在宿主上运行程序"，
是系统级能力；生物动作作用在**软环境**里。复用会让"生物能吃食物"
看起来像"生物拿到了宿主执行权"。而且授权开关必须能**单独**控制生物动作。

有一条回归测试专门锁住这个坑（`test_organism_act_is_a_whitelisted_permission`）。

##### 问题二：`age` 每 tick 翻倍（两个写入者）

`soft_environment/environment.py::tick()` 第 9 步有一条 Phase 2a 占位：

```python
# 9. 个体老化（Phase 2a 只有这一条"行为"）
for org in st.organisms.values():
    if org.alive:
        org.age += 1
```

原文注释已经说了它是占位 —— 那时没有生物生命周期，`age` 只能由世界推进。
但 3.4 之后 `age` 有了**权威写入者**：`life.Organism.step()` 的 `st.age += 1`
（而 `OrganismRecord.age` 只是 `life.OrganismState.age` 的存储形式，3.1 定案）。

两者叠加 → **实测 1000 tick 后 `age == 2000`**。任何基于 age 的机制
（寿命、世代、老化曲线）都会偏 2×，而且偏得静默。

**修法**：移除占位。`soft_environment` 不得 import `life`（依赖铁律），
所以老化只能由 bridge 侧驱动 —— 世界的职责到"提供环境"为止。

**影响范围已被钉死**：`population=0` 时 `organisms == {}`，
那条循环一次都不执行 → **锚点 `54e7f83aa72039a0` 零影响**（有测试锁）。
`population=1` 的指纹变了，而这正是用户预先批准的
（"`OrganismRecord` 已经正式成为世界状态的一部分"）。

**已知后果（已接受）**：只跑 `env.run(N)` 而不挂 Runtime 时，`age` 不再增长。
这正是 Phase 2a 结束的标志 —— "没有 brain、没有行为"的世界不再自行编造生物的时间。

---

#### 测试分层（用户 2026-09-21 指定）

| 层 | 内容 | 落位 |
|---|---|---|
| **A 单模块** | correct tool / correct entity / `INVALID_TARGET` / `INVALID_PARAMS` | `bridge/tests/test_actions.py`（40 项） |
| **B 跨模块** | Sensor 可见 zone → Entity Adapter → StateManager → Validator | `test_zones.py` + `test_loop.py` |
| **C 完整回路** | Sensor → Policy → Validator → Executor → Environment → Observation | `bridge/tests/test_loop.py`（31 项） |
| **D 回归** | `population=0` → 锚点 / `life/` → CLEAN / Q10 → MATCH | `test_loop.py` + 既有的 `test_budget.py` |

`bridge/tests/test_zones.py` 27 项。

**`population=1` 的 fingerprint 刻意不断言。** 用户已明确它不需要保持旧值；
钉死它等于造一个假契约 —— Phase 4 一旦把 jitter 接进 `observe()` 就必然变。
这里断言的是**确定性**（同输入同输出）与**可恢复性**，那才是真不变量。

---

#### 实测（`population=1`，seed=0，1000 tick）

```
wall            0.43 s
alive           True          death_cause   None
age             1000          ← 修复后（修复前 2000）
energy          54.589        health        97.700
suspicion       0.0（峰值 0.1131）             location  zone_01
fingerprint     ef98ce1e3288cb70

动作分布        organism.search 874 / organism.eat 60 / organism.rest 66
校验失败        0            回退（fallback）  0
```

三条读数需要解释：

1. **`organism.move` 在默认策略下 0 次** —— 起始 zone 是 `zone_01`，
   而 `stress` 峰值只有 **0.1461**，永远够不到策略阈值 0.55。
   所以 `move` 必须由测试**显式覆盖**（`move_policy` / `eat_policy`），
   否则"4 个动作都通了"就是假的。已覆盖。
2. **`suspicion` 恒为 0** —— 与 §20.13 测出的 monitor 悬崖一致：
   `monitor ≈ 0.26` 时累积阈值是 `activity + risk > 1.42`，
   而实际 `activity + risk ≈ 1.0`（`consume` 0.9 + `risk` 0.1）→ 衰减占优。
   **这不是 3.4 的 bug，是 3.3 已如实记录的尺度问题**，按用户裁定
   **不在 3.4 处理**（要作为后续独立实验：Environment disturbance → HUNTED-like regime → monitor spike）。
3. **`hunger` 区间 0.158 ~ 0.8244** —— 策略只在 `hunger > 0.45` **且视野内有食物**时吃，
   食物不在视野时只能 `search`（所以 search 占了 87%）。
   这是小策略的粗糙处，不是闭环的问题 —— Phase 4 换 LDM 即消失。

---

#### 交付物

| 文件 | 内容 |
|---|---|
| `bridge/zones.py` | 新增：zone → `Entity`，`location:` ID 的唯一真相源 |
| `bridge/actions.py` | 新增：动作映射 / `instantiate_arguments` / `build_registry` / `advance_suspicion` / `check_and_apply_death` |
| `bridge/loop.py` | 新增：`OrganismRuntime` / `survive_policy`（3.4.4 闭环） |
| `bridge/sensor.py` | 改为从 `zones` 取 zone 实体（去掉 `current`） |
| `ldm/tools/capability.py` | 新增 `PERM_ORGANISM_ACT`（纯加法，见问题一） |
| `ldm/model/decision_model.py` | `TARGET_TYPE_BY_TOOL` 加 2 条 organism 映射（纯加法） |
| `soft_environment/environment.py` | **移除** Phase 2a 占位老化（见问题二） |
| `bridge/__init__.py` | 惰性导出 3.4 的 17 个新名字（仍不拉起 torch / life） |
| `bridge/tests/test_zones.py` | 新增 27 项 |
| `bridge/tests/test_actions.py` | 新增 40 项 |
| `bridge/tests/test_loop.py` | 新增 31 项 |
| `bridge/tests/test_sensor.py` | 2 项改写（`current` 移除 + zone 缺口关闭） |

#### 验收

```
614 passed（515 → 614；新增 98 项）
life/ 基线 [CLEAN]，12 文件 sha256 全匹配
verify --ticks 1000                        → MATCH（1 个 split 点逐位一致）
population=0 基线                           → 54e7f83aa72039a0（未变）
1000 tick 闭环                              → alive / 0 校验失败 / 0 回退 / age == 1000
快照恢复（跑 100 → 快照 → restore → 再跑 100）→ 与连续跑 200 tick 完全一致
生物路径不消耗 RNG                          → 有牙齿（同一测试证明 env.tick() 确实会动 RNG）
import bridge 仍不拉起 soft_environment / life / ldm / torch / psutil
```

#### 明确**不做**（留给后续）

- ❌ 修 `monitor` 悬崖尺度（用户裁定：**现在不要处理**）
- ❌ 启用 `learning` / `evolution` / `reproduction`
- ❌ 重写 `life/` 或 LDM
- ❌ 把 3.3 的 jitter 接进 `observe()`（Phase 4，Brain 接入时一起定）
- ⏳ **待裁定**：`posture` 切换（`organism.posture` 动作？还是把 `change_strategy` 并进 `rest`？）

#### 下一步

```
3.5 Life Trace        扩展现有 life_trace 记录（不另开日志），补 observation / decision /
                      action / result / state delta
3.6 Single Organism E2E + 8 条硬验收标准（organism-single profile，1000 tick）
```

---

## §21 世界法则（用户 2026-09-21 定案）

> 本节是**世界观层**的裁定，优先级高于 §3 / §4 / §9 里任何与之冲突的旧表述。
> 旧表述若被本节推翻，会在 §21.3 的对照表里逐条标出。

### 21.1 一句话定义

> **Digital Organism 的世界不是"模拟出来的虚拟世界"，而是一个真实的
> Ubuntu 22.04 Guest OS（8 GB RAM / 80 GB 磁盘）；软环境只是这个世界的
> 物理观测器、规则引擎和裁判。**

由此统一：

```
真实 VM            = 世界
Soft Environment   = 世界规则
Organism           = 生活在世界里的生命
LDM                = 大脑
Memory             = 个体经验
Genome             = 可遗传参数
Food               = 受规则约束的资源凭证
CPU / RAM / Disk   = 物理资源
Root               = 真实能力跃迁
Death              = 真实生命周期终止
```

### 21.2 十五条法则（原文锁定，不再改）

| # | 法则 | 关键约束 |
|---|---|---|
| 1 | **VM 是世界边界** | `VM 外 = 不属于世界`。"进化到 root"必须是真实世界事件 |
| 2 | **资源是真的** | 真实 CPU/RAM/磁盘/进程/网络 → Soft Environment → World State。**不得伪造 `CPU=0.7` 当世界真相** |
| 3 | **8 GB 是物理常数** | `VM_RAM = 8 GB`、`DISK = 80~100 GB` 写死。世界维护 `safe / warning / critical` 三档预算 |
| 4 | **压力 ≠ 资源** | `resource`（如 `RAM available = 2.1 GB`）与 `pressure`（如 `0.82`）**分别存在、不得互相代替**。`资源 → 产生压力 → 触发规则` |
| 5 | **一切行动有代价** | `REST≈0 < SENSE 很低 < SEARCH 低 < MOVE 中 < READ 中 < REPRODUCE 高`。最终与真实 CPU/RAM 挂钩（比例关系即可，不必 1 cycle = 1 energy） |
| 6 | **Food 是真实资源凭证** | 落盘到 `/var/lib/digital-organism/food/`，每份只含 `id / energy / spawn_tick / expire_tick`，`max_food = 64` |
| 7 | **资源自动产生但非免费** | 系统资源充足→允许生成；紧张→降生成率；严重紧张→停止；恢复→恢复生成 |
| 8 | **进程是真实世界对象** | 不维护假的 `VirtualProcess`。实验进程加 `owner / experiment_id / organism_id / expendable`；`system` 进程不可清理 |
| 9 | **压力产生灾害事件** | `RAM>85% → RESOURCE_PRESSURE`；`>90% → ENVIRONMENT_DISTURBANCE`；`>95% → EMERGENCY`。优先级：**保护 VM > 保护实验 > 保护生物** |
| 10 | **世界时间** | 统一 `Tick`，第一版 `1 tick = 1 秒`。**分层监测**：CPU/RAM 每 1s、磁盘每 5s、进程每 2~5s、完整快照每 N tick |
| 11 | **感知有限** | 生物不得 `cat /proc`、读整个 FS、扫整个进程表、直查软环境内部库。只能拿到"自己 + 附近可见 + 环境摘要 + 允许的 OS 信息" |
| 12 | **权限是真实状态** | 不用 `privilege_level = 3`。来源于真实 Guest OS 的 UID/GID/capability，由软环境观察后写进 WorldState |
| 13 | **死亡** | `energy<=0 OR health<=0 OR age>=lifespan`。死后：停行为 + 释放实验资源 + 记 event，**但不删历史** |
| 14 | **繁殖是资源消耗** | `energy>=阈值 AND health>=阈值`，且不得突破 VM Resource Governor。"想生 + 有能量 + 世界有空间"三者缺一不可 |
| 15 | **世界不能为保护生态而作弊** | 不得偷偷补 energy / 强行生成 food / 自动复活生物。**否则观察到的不是进化，是环境导演** |

### 21.3 逐条对照现状（2026-09-21 实测核实）

判定口径：**✅ 已符合**（只差参数）／**◐ 部分符合**（有骨架，缺关键层）／
**✗ 冲突**（现有实现与法则相反）／**＋ 新增**（代码里完全没有）

| # | 现状（代码事实） | 判定 | 差距 / 影响面 |
|---|---|---|---|
| 1 | 无 VM；`Entity` 有 `machine` 类型；`ldm/environment/adapters/local.py` 采集本机 | ◐ | VM 内的"实验进程归属"约定未建（与 #8 同一件事） |
| 2 | `pressure.py::compute_simulated` 是**默认**，`GovernorPressureSource` 读真实值但注释原文写明"**刻意不参与生成/回收决策 —— 否则环境行为会随开发机的负载波动，实验无法复现**" | **✗ 冲突** | **最大一条。且直接撞确定性根基 —— 解法见 §21.4** |
| 3 | `ecosystem_budget_mb=2048`（给生态的预算，不是整机 8 GB）；`PressureConfig` 阈值 `warn 0.70 / critical 0.85 / emergency 0.95`；无 `DISK` 配置 | ◐ | **规则结构与法则三一致**（用户："阈值可调，结构不要变"）；缺"整机物理常数"层 |
| 4 | `EnvironmentPressure` 只有 3 个 **pressure** 量（`cpu / memory / resource`），**没有独立的绝对资源量**；`bridge/metabolism.py` 有 CU 口径的 `HostResourceProjection` | ◐ | 缺 `RAM available = 2.1 GB` 这类**绝对量**。法则四要的正是这一层 |
| 5 | `life` 的 `BEHAVIOR_SPECS` 有每行为 energy 代价，**但排序与法则五相反**（见下） | **✗ 冲突** | 且 energy ↔ 真实 CPU/RAM 的比例关系完全不存在 |
| 6 | `Food` 是纯内存 dataclass，无文件；`max_food = 128` | **✗ 冲突** | 落盘会引入磁盘 I/O + 快照/确定性新问题（inode / mtime 不可复现） |
| 7 | `resources.py` **已实现**：丰度高→生成率降、CPU 压力高→生成率降、到 `max_food` reject | ✅ | 仅 `max_food` 数值需从 128 → 64 |
| 8 | `processes.py` 注释原文："**这不是真实主机进程。** 它是软环境自建的生态对象"；`SandboxProcess` 只有 `cpu_cost / memory_cost / location / spawn_tick / expires_at` | **✗ 冲突** | 缺 `owner / experiment_id / organism_id / expendable` 四字段 |
| 9 | `EVENT_TYPES` 已有 `CPU_PRESSURE_RISE / CPU_PRESSURE_DROP / ENVIRONMENT_DISTURBANCE / RESOURCE_SHORTAGE`；`pressure.level` 已有分级 | ◐ | **事件名齐了，但"压力→触发规则"未接通**（`Governor.enforce=False`，进程池只有"到期回收"没有"按条件清理"） |
| 10 | `simulation/clock.py` + 单一 tick 节拍；**无墙钟绑定**、**无分层监测** | ＋ | `1 tick = 1 秒` 是新语义；分层监测要新建 |
| 11 | 3.2 的 `sensor.py` 正是干这个的：`observe()` 只给 `6 + 7 + 4` 个标量，不给世界容器 | ✅ | **且已被测试锁成不变量**（`test_context_carries_no_world_containers`）。只需补"允许的 OS 信息"白名单 |
| 12 | 无 UID/GID/capability 概念 | ＋ | 全新 |
| 13 | 死因是 `STARVED`（energy）/ `DEGRADED`（health）/ `DETECTED`（`suspicion >= 1.0`）。**`lifespan` 字段在代码里完全不存在**（已 grep 全仓） | **✗ 冲突** | ① `lifespan` 全新；② **`DETECTED` 不在法则十三的死因列表里** —— 需裁定；③ 死后**不释放资源**（`check_and_apply_death` 只写 `alive=False`） |
| 14 | `organism.reproduce` 规格已写但**不注册**（3.4 定的）；`life` 的 `replicate` = energy `-9.00` + `copies=1`；`enforce_budget=False` | ◐ | 缺 VM Governor 闸门（与 #3 / #9 同一件事） |
| 15 | `try_spawn` / `compute_simulated` 只看**食物数与进程数**，不看生物状态 ✅；`life` 的 `recover` 是生物自己花能量换健康 ✅；无"世界救活生物"逻辑 ✅ | ✅ | **但** `abundance_multiplier`（食物少→生成率升）是一条自动补给负反馈，会削平稀缺 → 见 §21.6 裁定项 4 |

#### 法则五的排序冲突（具体数字）

```
用户要的：  REST ≈ 0   <  SENSE 很低  <  SEARCH 低  <  MOVE 中  <  READ 中  <  REPRODUCE 高

life 实际（BEHAVIOR_SPECS，energy 一栏）：
  consume   -0.20   ← 我们映射成 EAT
  idle      -0.30
  hide      -0.55   ← 映射成 MOVE       ✔ 与"中"相符
  adapt     -1.05   ← 映射成 SEARCH     ✗ 是第二贵，用户要"低"
  recover   -1.60   ← 映射成 REST       ✗ **是最贵的**，用户要"≈ 0"
  replicate -9.00   ← 映射成 REPRODUCE  ✔ 与"高"相符
```

根因不是数值调错，是**语义不同**：`life` 的 `recover` 是"**能量大耗换健康大补**"
（一次刻意的交易），而法则五的 `REST` 是"近乎免费地待着"。
`life` 里真正对应"近乎免费地待着"的是 **`idle`**。

⚠️ 而 `life/` 是**冻结模块**（`freeze.py verify` 有 sha256 清单）。
所以这条冲突只能三选一：改映射、或给 `life` 加一个"免解冻"的适配层、或解冻 `life/`。

### 21.4 ⚠️ 法则二与确定性根基的冲突，以及解法

#### 冲突

```
Phase 2a 立下的硬不变量：snapshot → restore → 逐位一致
                         （学习 / hard example / 行为回放 / A-B 全部依赖它）

法则二要求：              世界状态 ← 真实 CPU / RAM / 磁盘 / 进程

真实读数天然不可复现 → restore 无法复现 → 上面那条不变量当场失效
```

`pressure.py` 的注释就是这个冲突的历史证据：

> "`governor` 模式现在只影响压力读数，**不驱动任何生成/回收决策** ——
> 否则环境行为会随开发机的负载波动，实验无法复现。"

#### 解法：真实读数当**外生输入流**，并**录进快照**

```
真实 VM
   │  分层采样（法则十）
   ▼
Monitor  ──▶  本 tick 的实测读数  ──▶  写进 SoftWorldState 的独立字段
                                              │
                                              ├──▶ 世界规则吃它（法则二满足）
                                              └──▶ **进快照**
                                                      │
                                        restore 时**重放当时记下的读数**，
                                        而不是重新采样
```

**这样同时拿到三样东西**：

1. **法则二满足** —— 世界规则吃的确实是真实读数；
2. **Phase 2a 不变量保住** —— restore 重放录下的值，逐位一致；
3. **多一个能力** —— 录下来的读数可以在**任何机器上离线重放**。
   于是"在 8 GB VM 上录一段真实轨迹 → 搬到开发机反复分析/对照"成为可能。
   这对学习与进化实验是必需的（否则每次对照都要重跑真机）。

**分层**（正好落实法则四的 `resource ≠ pressure`）：

```
measured 层   真实读数（绝对量：MB / % / 进程数）  ← 进快照，来自 Monitor
derived  层   pressure / level / 规则输出          ← 纯函数，可由 measured 层重算
```

`derived` 层**不进快照**（可重算），这样快照不会因为多存一层而膨胀。
`measured` 层每 tick 只存几个标量，开销可忽略。

**关键纪律**：Monitor 的采样**必须走 `SoftEnvironment` 自己的 RNG 无关路径**，
且**不得**在 `observe()` 里被调用（否则回到"多看一眼改变未来"）。
采样只发生在 `env.tick()` 里，与 `food/process` 的生成同一层级。

### 21.5 迁移就绪清单（目标：Ubuntu 22.04 / 8 GB RAM / 80 GB 磁盘）

> 口径：**对标虚拟机，不对标开发机**。开发机（Windows / 16 GB / 24 核）的数字
> 只作量级参考，`runs/baselines/rss_baseline.md` 里已自己写明这一点。

#### A. 平台可移植性审计结论：**没有任何一处会在 Linux 上硬崩溃**

> ⚠️ 这一条是**修正过的**。初稿曾把 `rss_baseline.py` 判成"唯一一处硬崩溃"，
> 复核时发现整段 Windows 调用**外面包着 `try/except Exception: pass`**
> （连 `import ctypes.wintypes` 在 Linux 上的 `ModuleNotFoundError` 也被兜住）——
> 所以它是**静默降级**，不是崩溃。**不能拿它当阻塞项。**

三处平台相关，全部为低严重度：

| 位置 | 实际行为 | 严重度 |
|---|---|---|
| `runs/baselines/rss_baseline.py:59-91` | 整段在 `try/except Exception: pass` 里。Linux 上 `import ctypes.wintypes` 失败 → 被兜住 → **只丢 `total_ram_gb` / `avail_ram_gb` 两个字段**，报告少两个数字。**可选修**：`psutil` 已是依赖，加一个 Linux 分支即可（`psutil.virtual_memory()`） | 低（只影响基线报告的两个字段） |
| `ldm/executor/sandbox.py:53,78` | `LDM_SANDBOX_ROOTS` / `LDM_ALLOWED_COMMANDS` 硬编码按 `;` 切分。Linux 习惯用 `:` 或空格 → 环境变量**静默不生效**（默认值仍可用，所以不报错） | 低（默认值够用；要用环境变量扩展时才会踩） |
| `ldm/executor/sandbox.py:88` | `exe.endswith(".exe")` 去后缀 —— Linux 上无害，但缺 Linux 侧的无害化（如 `./script`） | 低 |

**已经处理好、不用动的**：

- `runs/baselines/rss_probe.py` **有 Linux 分支**（`/proc/self/status` → `VmRSS`）；
- `simulation/runtime.py` 的 `os.replace` 重试在 Linux 上只是多余、无害；
- `DEFAULT_COMMAND_WHITELIST` 已同时含 Windows（`where` / `tasklist` / `ipconfig`）
  与 Linux（`ls` / `cat` / `uname` / `ifconfig` / `ps`）命令；
- `ldm/environment/adapters/local.py:223` 在 Windows 上省略 `owner`，
  **Linux 上反而能拿到更多**（不是问题）。

**结论：迁移的阻塞项不在代码里。** 真正要动手的是 §21.3 那几条冲突（法则二/五/六/八/十三）。

#### B. 8 GB 内存预算（法则三）

| 项 | 现状 | 8 GB 下的判断 |
|---|---|---|
| `ecosystem_budget_mb` | `2048` | **可保留**（给生态 2 GB，不把 8 GB 全吃 —— 这条早已定案） |
| torch 运行时 RSS | **200.4 MB**（Phase 0 实测） | 目标机是 Linux，**无 Windows 图形栈开销**，应低于此值 |
| 10M 模型权重 fp32 | 39.71 MB | 可忽略。**真正的杠杆是进程数 / 快照日志缓冲 / batch 大小**（已定案） |
| `max_processes` | 64 | 法则三要 `≤ 32~64` ✅ 已在范围内 |
| `max_food` | 128 | 法则六要 **64** → 需下调 |

#### C. 80 GB 磁盘预算

| 项 | 实测 | 判断 |
|---|---|---|
| 整个项目 | **2.4 GB** | 宽裕 |
| `data/` + `data_v2/` | **899 MB + 870 MB = 1.77 GB** | **这是训练数据集，占了 74%。迁移时可以不带**（能重新生成），也可只带 `data_v3_mine/`（79 MB） |
| `runs/` | 541 MB | 建议精简后再带（历史日志） |
| 代码本体 | `ldm` 1.9 MB + `bridge` 292 KB + `soft_environment` 184 KB + `simulation` 148 KB + `life` 184 KB ≈ **2.7 MB** | 可忽略 |
| 推算的 trajectory 日志 | 146 B / 个体·tick（Phase 2a 实测） | **磁盘压力的真正来源**。16 个体 × 10 万 tick ≈ 234 MB → 80 GB 够，但要开降采样（法则十七已提"Trajectory 默认降采样"） |

#### D. Python / 依赖

```
requires-python >= 3.10        ← Ubuntu 22.04 自带 3.10.12 ✅ 正好够
dependencies: pydantic>=2.5, psutil>=5.9, PyYAML>=6.0, numpy>=1.24
optional:     torch>=2.0 (model 组)
```

Ubuntu 22.04 上需要：`python3.10-venv`（apt）、`torch` 装 **CPU wheel**
（`--index-url https://download.pytorch.org/whl/cpu`，别拉 CUDA 版 —— 那是几个 GB）。

### 21.6 六项裁定（用户 2026-09-21 定死，**不再悬着**）

| # | 裁定 | 后果 |
|---|---|---|
| 1 | **先做"外生输入记录/回放"，再接真实 VM 采样** | 顺序：`MeasuredInputRecorder` / `MeasuredInputReplay` 先行；Ubuntu VM 的 `psutil` 数据**之后**才进它。**不会砸掉已建立的确定性恢复基础** |
| 2 | **`suspicion → DETECTED` 不作为死亡条件**；保留为**环境威胁/事件** | 死亡只由 `STARVATION / HEALTH_ZERO / AGE_LIMIT`（+ 以后明确增加的真正环境灾害）触发。`life` 的"规避宿主检测"语义**不得污染** Digital Organism 世界 |
| 3 | **`REST → life.idle`**；不映射 `recover`，**不治疗 health** | 以后真要治疗，新增 `RECOVER` 动作，**不复用 `REST`** |
| 4 | **`abundance_multiplier` 默认关闭**；留作独立实验变量 | 实验对照：`ECO-OPEN-LOOP` vs `ECO-NEGATIVE-FEEDBACK` |
| 5 | **Food / 真实进程全部按外生输入流处理并可回放**；核心循环**不依赖 inode/mtime/PID/真实时序** | 第一版 Food **仍保持轻量逻辑资源**，不真的创建大量文件 |
| 6 | **Tick 是逻辑时间，不绑墙钟** | `1 tick = 0.01s / 1s / 尽可能快` 都合法。VM 监测按**真实时间**采样；Simulation **尽可能快**跑 tick。两者**不得绑定** → 1000 / 100k / 1M tick 都能跑，不用真的等 |

#### 裁定 2 的展开：`DETECTED` 改道

```
suspicion ──▶ DETECTED ──▶ EnvironmentEvent / Threat      （新路径，不杀生物）
死亡      ──▶ STARVATION / HEALTH_ZERO / AGE_LIMIT        （只此三条 + 未来灾害）
```

理由（用户原话）："否则 `life/` 原来的'规避宿主检测'语义会污染你的 Digital Organism 世界。"
与已定案一致：`life = 生命机制参考`，`Digital Organism = 新世界规则` ——
**不把 `life` 的 fitness/death 语义硬搬过来。**

#### 裁定 6 的展开：两个时钟分离

```
VM 监测      → 按真实时间采样（CPU/RAM 1s、磁盘 5s、进程 2~5s）
Simulation   → tick 尽可能快推进（逻辑时间）
```

⚠️ 由此推出一个**实现要求**：外生输入日志必须**按 tick 索引**，
不能按墙钟索引 —— 否则"很多 tick 共享一个采样"在回放时无法精确重建。
详见 §21.7。

### 21.7 外生输入层（Phase 4-A）

**最终锁定的层次**（用户原文）：

```
真实 VM → Measurement → External Input Log → Soft Environment Rules
       → Organism Observation → Brain / LDM → Action
       → 真实 VM / 受控对象 → Measurement
```

而快照的定义是：

```
Snapshot = 世界状态 + RNG + 外生输入游标
```

**不是** `Snapshot = 试图冻结整个 Linux`。

#### 两个时钟 → 日志必须按 tick 索引

```
墙钟：sampler 每 1s 刷一次读数
tick：尽可能快，1s 内可能跑几百个 tick

→ 很多 tick 共享同一次采样
→ 所以日志记的是「**每个 tick 生效的读数**」，不是「每次采样的时刻」
```

这样回放才是逐位精确的：`log[tick]` 就是那一 tick 世界吃到的值。

#### 默认必须零影响

`none` 模式下不产生任何外生输入，`to_dict()` **不得**出现新键 ——
否则 `population=0` 锚点 `54e7f83aa72039a0` 当场碎。
（`SoftWorldState.to_dict()` 是**手写字典**，加 dataclass 字段不会自动进指纹，
所以这一条可以做到。有测试锁。）

#### 模式

```
none     默认。无外生输入，行为与 Phase 2a 逐位一致（锚点安全）
record   采样真实机器 → 追加进日志 → 喂给世界
replay   从日志按游标读 → 喂给世界（不采样）
```

`record` 与 `replay` 的区别只在**输入从哪来**，世界侧完全一样 ——
所以"录一段 → 搬走 → 重放"能逐位对上。

---

### 21.8 Phase 4-A 交付（2026-09-21 完成并实测）

#### 交付物

| 文件 | 内容 |
|---|---|
| `soft_environment/measured.py` | **新增**。`MeasuredInput` / `MeasuredInputLog` / `MeasuredInputSampler` / `MeasuredInputRecorder` / `MeasuredInputReplay` / `make_measured_source` |
| `soft_environment/state.py` | `SoftWorldState` 加 `measured` / `measured_cursor`；`to_dict()` **条件包含**；`__setstate__` 补 `setdefault` 兼容旧快照 |
| `soft_environment/config.py` | `SoftEnvConfig` 加 5 个 measured 字段 + `__post_init__` **交叉校验**；`PressureConfig.mode` 加 `measured` |
| `soft_environment/pressure.py` | `compute_from_measured()` —— **纯函数**，真实读数 → 压力，不碰 RNG |
| `soft_environment/environment.py` | `tick()` 插入 **步骤 1.5**（消费读数）；压力按 mode 分派；`snapshot()` 存前缀摘要；`restore(measured_log=)` 校验摘要 |
| `simulation/engine.py` | `verify_restore` 支持外生输入（record → replay 无损性验证）；`metrics.jsonl` 条件加 measured 列 |
| `simulation/cli.py` | `--measured {none,record,replay}` / `--measured-log` / `--measured-*`；record 落盘台账 |
| `simulation/config_loader.py` | YAML 新增 `measured:` 段；`pressure` 改为**构造时传入**（不再绕过 `__post_init__`） |
| `soft_environment/tests/test_measured.py` | **新增 37 项** |

测试总数 **614 → 654**（+40），全绿；`life/` 冻结校验 `[CLEAN]` 12 文件 sha256。

#### 四组硬校验（全过）

```
population=0 锚点            54e7f83aa72039a0   MATCH（未动）
verify --ticks 1000          MATCH（1 个 split 点）
import bridge 之后           soft_environment / life / ldm / torch / psutil 一个都没被拉起
import 软环境之后            psutil 未被拉起（采样器里惰性 import）
```

#### 真机端到端实测（500 tick，population=0，开发机）

```
record   指纹 212d42ea4169b8f9   台账 measured.jsonl 500 条
replay   指纹 212d42ea4169b8f9
         events.jsonl / population.jsonl / metrics.jsonl **三份逐字节相同**
```

读数样例（**注意：这是开发机，16 GB / 652 GB，不是目标 VM**）：

```json
{"tick":1,"cpu_pct":0.0,"mem_used_frac":0.853,"mem_used_mb":13736.9,
 "mem_total_mb":16104.2,"disk_used_frac":0.3952,"disk_used_gb":258.0,
 "disk_total_gb":652.9,"proc_count":316,"sampled_at":1789986574.79}
```

#### ⚠️ 回放跨机器的口径（**迁移前必读**）

```
✅ 可移植：cpu_pct / mem_used_frac / disk_used_frac     —— 都是比值
❌ 不可移植：mem_total_mb / mem_used_mb / disk_total_gb / disk_used_gb
            这些描述的是**录制机**，搬到 8 GB VM 上就是假的
```

`sampled_at` 不进指纹（裁定 6），所以**同一段日志在任何机器上重放得到同一指纹** ——
这正是它能在开发机上分析 VM 数据的原因。但绝对量字段的语义必须记住是"录制机的"。

#### ⚠️ 压力**确实**驱动生成（本次核实，推翻了一条旧注释）

`resources.pressure_multiplier` 用 `state.pressure.cpu` 闸住生成率：

```
cpu <= warn(0.70)        → 倍率 1.0（不干预）
cpu >= emergency(0.95)   → 倍率 0.0（生成归零）
```

所以 `pressure.py` 里那句"governor 只影响压力读数，不驱动任何生成/回收决策"
**前提是错的**。两条推论：

1. `governor` 模式（实时、未记录）**不能接线** —— 一接上，资源生成就随开发机负载波动；
2. `measured` 模式驱动生成是**安全的**，因为整段可回放。
   → 外生输入因此不只是遥测，它是**世界规则的一个输入**（法则二 / 法则七）。

实测确认：读数恒为 `cpu=0.99` 时，400 tick 内新食物创建数为 **0**；
恒为 `cpu=0.05` 时正常产生。有测试锁（`test_a_saturated_cpu_log_starves_the_world_of_new_food`）。

#### `governor` 模式：从未接线的死代码 → 现在响亮拒绝

历史行为：`--pressure governor` 声称"读真机读数"，实际掉进 `compute_simulated`，
**静默等于 simulated**。Phase 4-A 起 `SoftEnvironment.start()` 与 CLI 都直接拒绝它
（`NotImplementedError` / exit 2），并指向 `measured` 这条可复现的真读数路径。

`GovernorPressureSource` 保留仅为口径参考（`compute_from_measured` 的分量映射沿用它）。

#### 磁盘成本（实测，population=0，500 tick）

```
measured.jsonl      240 B/tick     ← 外生输入台账本身
metrics.jsonl      +215 B/tick     ← 内联的 measured 块（与台账重复）
events.jsonl        +48 B/500tick  ← 压力不同 → 事件不同
population.jsonl      0 B
────────────────────────────────
合计               ≈ 455 B/tick，且**与 population 无关**（每 tick 一行）
```

100k tick ≈ 45 MB。若磁盘再次成为闸门，**第一杠杆是去掉 metrics.jsonl 里内联的
measured 块**（它与 measured.jsonl 按 tick 可 join，是冗余的）。

#### 六条错配路径全部响亮报错（无一条静默）

```
pressure=measured 但 source=none       ValueError（配置层交叉校验）
measured_source 拼错                    ValueError（不静默退化成 none）
pressure.mode 拼错                      ValueError
replay 不给日志                         ValueError（不静默退回 none）
日志不够长                              IndexError（不静默退回模拟压力）
restore 拿错日志                        ValueError（摘要不符 —— 否则静默跑出另一条轨迹）
```

#### 新增的机制性保证

```
tick() 步骤顺序固定为 1 → 1.5 → 2..8
  1.5 在 `tick += 1` 之后   → 日志按 tick 索引
  1.5 在算压力之前          → 本 tick 压力吃本 tick 读数

measured 路径算压力**一次 RNG 都不消耗**（有签名级测试：参数表里不许有 rng）
  → 所以"回放逐位一致"有机制来源，不是碰巧

快照不含日志，只含**已消费前缀的 sha256**
  → 日志长 10 倍不改变快照一个字节（有测试）
  → SNAPSHOT_VERSION 不用升（纯加法 + .get() 兼容）
```

### 21.9 Phase 4-B 交付：死因改道（用户裁定 2，2026-09-21 完成并实测）

**改的是一条世界规则，不是清理代码。** 裁定 2 原文：

> `suspicion → DETECTED` **不作为死亡条件**，保留为环境威胁/事件；
> death only by `STARVATION / HEALTH_ZERO / AGE_LIMIT`。

#### 死因表（改道后，**只有三条**）

| 死因 | 触发 | 来源 |
|---|---|---|
| `STARVATION` | `energy <= 0` | `life` 的 `STARVED`，**改名** |
| `HEALTH_ZERO` | `health <= 0` | `life` 的 `DEGRADED`，**改名** |
| `AGE_LIMIT` | `age >= cfg.organism_lifespan` | **软环境新增**，`life` 里没有 |

`life` 原生的 `DETECTED` / `CLEARED` **被显式挡在 `bridge` 层之外**，永不写回 `rec.death_cause`。

#### 名字翻译（bridge 层的事，与 `stress ↔ risk` 同类）

```
life 说 STARVED  →  世界说 STARVATION
life 说 DEGRADED →  世界说 HEALTH_ZERO
life 说 DETECTED →  世界说 "这是威胁，不是死因"（不翻译成死因）
```

#### 交付物

| 文件 | 改动 |
|---|---|
| `soft_environment/state.py` | `OrganismRecord` 新增 `flagged: bool = False`（威胁已发出的记忆） |
| `soft_environment/config.py` | 新增 `organism_lifespan: int \| None = None`（默认**不限**）、`organism_threat_suspicion: float = 1.00`、`SUSPICION_MAX = 1.5` |
| `soft_environment/events.py` | `EVENT_TYPES` 新增 `ORGANISM_DETECTED`（名字刻意沿用旧死因名，好让"降级"一眼可见） |
| `bridge/actions.py` | `check_and_apply_death` 重写：威胁 → 能量/健康（改名）→ 寿命；新增 `DEATH_*` 常量与 `_LIFE_CAUSE_TO_WORLD` / `_LIFE_CAUSES_DEMOTED` |
| `bridge/__init__.py` | 导出 5 个新名字 |
| `bridge/tests/test_actions.py` | 删 2 项旧测试，**加 14 项**（见下） |

#### 威胁是**事件**，不是每 tick 的状态（边沿触发）

```
suspicion >= cfg.organism_threat_suspicion 且 not rec.flagged
  → rec.flagged = True
  → 发一次 ORGANISM_DETECTED
之后不再发（哪怕 suspicion 一直高）
```

没有 `flagged` 这条记忆，就会变成每 tick 刷一条的日志洪水。
**`flagged` 是"这件事发生过"的持久记忆，不是"正在发生"的瞬时状态。**

#### 闭环实证（真机，非单测）

| 场景 | 配置 | 结果 |
|---|---|---|
| 饥饿 | `initial_food=0`，`food_spawn_interval=1e9` | tick 51 死，`cause=STARVATION`，`energy=-0.73` |
| 寿终 | `organism_lifespan=100` | **tick 100** 死，`cause=AGE_LIMIT`，`age=100` |
| 威胁 | `organism_threat_suspicion=0.05` | tick 1 发 **1 次** `ORGANISM_DETECTED`（`suspicion=0.1131`），**生物不死**，`flagged=True` |
| 默认 | 1000 tick，`population=1` | `flagged=False`，`death_cause=None`，`alive=True` |

**跨阶段锚点复查**：`population=0` → `54e7f83aa72039a0`，**未漂移**。
（`OrganismRecord` 加了 `flagged`，但 `population=0` 时 organisms 字典为空 → 不影响指纹。）

`population>=1` 的指纹**变了**（Phase 3.4 的 `ef98ce1e3288cb70` → `d3ce5dbb62bcc4c1`）：
因为 `OrganismRecord` 多了一个字段。**这是预期的，`population>=1` 的指纹不是跨阶段锁。**

#### 台账口径（核实过，不是缺陷）

```
世界事件队列 state.events  → 只有环境自己的时间线
                            （FOOD_SPAWNED / PROCESS_CREATED / RESOURCE_SHORTAGE / ...）
                            **没有** organism 动作事件 —— 这是双台账分工，设计如此

organism 动作              → 在 bridge 的 step 台账里
                            row["decision"]["tool_id"]  = 动作名
                            row["effect"]["life_behavior"] = 落到哪个 life 行为
```

1000 tick 实测分布：`organism.search 874 / organism.rest 66 / organism.eat 60`；
世界事件 `480` 条（`FOOD_SPAWNED 146 / PROCESS_CREATED 104 / RESOURCE_SHORTAGE 99 /
PROCESS_KILLED 79 / FOOD_EXPIRED 52`）。

#### ⚠️ 重大发现：`HEALTH_ZERO` **结构性不可达**（需裁定）

裁定 2 说死因是 `STARVATION / HEALTH_ZERO / AGE_LIMIT` 三条。实测下来**只有两条打得出**。

`health` 的变化**只**来自动作规格 `spec.health`：

| 动作 | `life` 行为 | Δhealth | 状态 |
|---|---|---|---|
| `organism.eat` | `consume` | **-0.06** | 启用 |
| `organism.search` | `adapt` | **-0.04** | 启用 |
| `organism.reproduce` | `replicate` | **-0.60** | **未启用** |
| （回退） | `idle` | **+0.10** | 兜底 |
| `organism.move` | `hide` | +0.04 | 启用 |
| `organism.rest` | `recover` | **+1.90** | 启用 → **裁定 3 后改映射为 `idle`** |

> ⚠️ 上表最后一行是 **Phase 4-B 当时的**状态。裁定 3 之后
> `organism.rest` 已改映射到 `idle`（+0.10）—— 见 §21.11。
> 本节其余数字是改映射**之前**的实测，保留作对照。

**扣血的只有 `adapt`/`consume`（极小），唯一有意义的扣血动作 `replicate` 是关的；
而 `idle` 是净治疗且能量最便宜（-0.30）→ LDM 自然偏多选它。**

实测净漂移（富食，5000 tick）：

```
rest → recover : 4135 adapt / 262 consume / 603 recover  → 净 +0.193/tick（撞满值 100）
rest → idle    : 3093 adapt / 187 consume / 1720 idle    → 净 +0.0074/tick（仍向上）
```

20000 tick 长程实测：`health` 在 **96 ~ 100** 之间震荡，**从不趋向 0**。

**结论**：`HEALTH_ZERO` 在当前动作集下**打不出来**。真正会触发的死因是
`STARVATION`（食物耗尽）与 `AGE_LIMIT`（若开启）。

**注意**：裁定 3（`REST → life.idle`）**不是**这个问题的解 ——
实测 `rest→idle` 后净漂移仍是 **+0.0074/tick**（`idle` 自己就 +0.10）。
要让 `HEALTH_ZERO` 可达，需要动的是**规则本身**（例如：`idle` 不治疗、
`adapt` 扣血加大、或饥饿时按比例扣血），**不是换映射**。

→ 用户裁定：**不加被动扣血，保留不可达**（§21.10）。

#### 14 项新测试（`bridge/tests/test_actions.py`）

威胁不致死 / 边沿触发只发一次 / `life` 塞不回被降级的死因（有牙齿）/
低于威胁线不发 / 饥饿改名 / 健康改名 / 到寿命 `AGE_LIMIT` /
寿命默认关闭 / 饥饿优先于寿命 / 威胁线默认值等于 `life` 的 /
`SUSPICION_MAX` 与 `bridge.host` 一致 / 配置拒绝永不触发的威胁线 /
配置拒绝退化寿命值。

全量测试：**654 → 666 passed**（删 2 加 14）。

#### 本次**不做**

- 不改 `HEALTH_ZERO` 的可达性 → **已由用户裁定，见 §21.10**
- 不动 `posture` 切换（`organism.posture` 动作 vs 并进某个动作）—— 仍悬空
- 不动裁定 4 / 5（**裁定 3 已在 §21.11 落地**）

### 21.10 `HEALTH_ZERO` 裁定：**保留为合法终态，但当前不可达**（用户 2026-09-21 锁死）

#### 裁定原文

```text
死亡：
  STARVATION
  AGE_LIMIT
  HEALTH_ZERO（暂保留，但当前不可达）

HEALTH_ZERO 的触发机制延后到真正设计"伤害来源"时再实现。
```

#### 结论（用户给的原话，直接采用）

> **`HEALTH_ZERO` 已定义为合法死亡终态，但当前世界规则没有提供足以使其到达的
> 伤害机制，因此当前不可达；不通过人为增加被动扣血解决。**

用户判断：**这比为了覆盖一个枚举值而造规则更有价值。** 实测已经证明它不可达，
这个结果本身就是有效实验结论，不靠人为调参把它"做出来"。

#### 语义（用户定）

```text
energy  →  生存资源
health  →  生命结构状态
```

#### 两条禁止（用户明令）

```text
❌ 让 idle / rest 偷偷治疗 health
❌ 凭空加入「每 tick -0.01 health」
```

理由：**否则 `health` 只是一个人工死亡计时器**，不是生命结构状态。

#### 未来的伤害来源钩子（延后实现）

```text
环境扰动 / 危险行为 / 真实资源事故 / 其他生物或环境攻击
  → damage
  → health
  → 0
  → HEALTH_ZERO
```

只有接上**真正的伤害来源**，`HEALTH_ZERO` 才具备语义。在那之前不加任何被动扣血。

#### 锁死的边界（三条，不再改）

```text
suspicion 触顶  →  ORGANISM_DETECTED  →  威胁事件，不致死
死亡            →  STARVATION / HEALTH_ZERO / AGE_LIMIT
DETECTED        →  永不作为死亡原因
```

#### 代码落地

| 位置 | 内容 |
|---|---|
| `bridge/actions.py` | 死因块加长注释：写明"合法终态但当前不可达"、实测依据、未来钩子、禁止事项 |
| `bridge/actions.py` | 新增 `DEATH_HEALTH_ZERO_CURRENTLY_UNREACHABLE = True`（可机检的声明） |
| `bridge/__init__.py` | 导出该常量 |
| `bridge/tests/test_actions.py` | 新增**绊线测试** `test_health_zero_is_declared_but_currently_unreachable` |

绊线测试断言的是**结构性事实**，不是"碰巧没跑到"：

```
1. DEATH_HEALTH_ZERO 在 DEATH_CAUSES 里（声明）
2. DEATH_HEALTH_ZERO_CURRENTLY_UNREACHABLE is True
3. 唯一"扣得比 idle 补得还多"的行为 == ['replicate']，且 replicate 未启用
```

以后真加了伤害来源，这个测试会失败 → **强制有意识地**翻常量 + 改写测试，
而不是随手改断言。已验证它有牙齿（临时启用 `replicate` → 断言失败）。

#### ⚠️ 当时未决（现已由裁定 3 解决，见 §21.11）

裁定说"不要让 `idle`、`rest` 偷偷治疗 health"，但又说"**当前 Phase 3/4 不改 health 规则**"。
这两句对**当下**是冲突的：

```
idle    +0.10 health   ← life/config.py::BEHAVIOR_SPECS，life/ 冻结
recover +1.90 health   ← 同上；organism.rest 当时映射到它
```

要真正去掉，必须动**冻结的 `life/`**。用户后续裁定为 **B 方案**：
只做 bridge 映射改动（`rest → idle`），**不解冻 `life/`** → §21.11。

### 21.11 裁定 3 交付：`REST → idle`（用户 2026-09-21 选 B，已完成并实测）

#### 用户裁定原文

```text
organism.rest
    ↓
life.idle
```

四条理由（用户原话）：

```
① 不解冻 life/，冻结基线继续保持
② 不修改 idle +0.10 这个既有 health 规则
③ 把 rest → recover 的错误语义纠正掉：recover 是"消耗资源换健康"，不是休息
④ HEALTH_ZERO 依然当前不可达，这个结论继续保留
```

#### 语义（用户要求写准，原话）

> **REST 本身不应承担治疗语义，但由于 `life.idle` 当前自带 `+0.10 health`，
> 映射后的 REST 仍会产生轻微 health 增益。**

```text
现在：REST → idle    → +0.10 health
以前：REST → recover → +1.90 health     ← 语义错误
```

以后真正设计"伤害 / 健康恢复系统"时，再**整体重审** `health` 规则，**不现在动 `life/`**。

#### 改动

| 位置 | 改动 |
|---|---|
| `bridge/actions.py` | `ACTION_TO_LIFE_BEHAVIOR["organism.rest"]`：`"recover"` → `"idle"` |
| `bridge/actions.py` | 模块 docstring 映射表更新；新增"裁定 3：语义要写准"小节；说明 `recover` 从此**没有动作入口** |
| `bridge/actions.py` | `organism.rest` 的 `ToolSpec.description`：改为"休息：降到最低活动（对应 life 的 idle）。休息≠治疗" |
| `bridge/tests/test_actions.py` | `test_rest_raises_health_and_costs_more_energy` → 重写为 `test_rest_maps_to_idle_not_recover` |
| `bridge/tests/test_actions.py` | 新增 `test_no_enabled_action_maps_to_recover_any_more` |

`life/` **一个字节没动**（12 文件 sha256 仍 `[CLEAN]`）。

#### 实测：行为确实变了（预期）

`population=1`，seed=0，1000 tick：

| 指标 | 裁定 3 之前 | 裁定 3 之后 |
|---|---|---|
| 动作分布 | `search 874 / rest 66 / eat 60` | `search 773 / rest 177 / eat 50` |
| `life` 行为 | `adapt 874 / recover 66 / consume 60` | `adapt 773 / idle 177 / consume 50` |
| `energy` | 54.589 | **27.078** |
| `health` | 97.700 | **79.660** |
| `suspicion` 峰值 | 0.1131 | 0.1131 |
| `alive` / `death_cause` | True / None | True / None |
| fingerprint | `d3ce5dbb62bcc4c1` | `63ef576e2ed99d…`（变了，预期） |

`rest` 从 66 → **177** 次：因为 `idle` 能量代价只有 `recover` 的 1/5（-0.30 vs -1.60），
LDM 自然多休息。`health` 从 97.70 掉到 79.66 —— **这正是裁定 3 想要的**：
`rest` 不再是一个大补。

#### 四条硬校验（全过）

```
population=0 锚点       54e7f83aa72039a0   MATCH（未漂移）
life/ 冻结              12 文件 sha256 全匹配 [CLEAN]
verify --ticks 1000     MATCH（逐位一致）
HEALTH_ZERO 可达性      仍不可达：20000 tick 富食 health 在 89.8~99.6 震荡
                        净漂移 +0.00507/tick（仍为正）
```

> **注意**：`simulation.cli verify` 的指纹**没有变**。
> 因为 `simulation.cli` 只跑软环境（不驱动 LDM 循环），而 `rest → idle` 是
> **bridge 层**映射 —— 改动被正确隔离，没有渗进软环境。

#### 饥饿场景复核

`initial_food=0` + 不生成食物：仍是 **tick 51 死，`cause=STARVATION`**（与改前逐位一致）。
说明该场景下 LDM 从不选 `rest`，映射改动对它无影响。

#### 测试

`667 → 668 passed`（删 1 加 2）。

### 21.12 3.4 Action Adapter 验收（2026-09-21，只验证不改机制）

用户裁定这批收口后，进入 3.4 Action Adapter 验收。**这一阶段只验证，不扩生命机制。**

#### 锁定的动作空间（用户 2026-09-21 定死）

```text
organism.search → life.adapt
organism.move   → life.hide
organism.eat    → life.consume
organism.rest   → life.idle
```

`posture` = **内部状态**，不是独立 Action。`abundance_multiplier` 默认 OFF（见下方 ⚠️）。

#### 执行链 7 段追踪（`population=1`，seed=0，tick 1 实例）

```
① Observation     self.location=zone_01  food_count=7  proc_count=2  level=CRITICAL
② Entity 同步     12 个实体进状态库（food 7 / location 3 / sandbox_process 2 / organism 1）
③ Decision        action_type=tool_call  tool_id=organism.search  target_id=None  args={}
④ Validator       ok=True  code=None
⑤ Executor        success=True  tool=organism.search  error=None
⑥ SoftEnv 效果    life_behavior=adapt  activity=0.5  energy_delta=-1.23
⑦ OrganismState   energy=60.770 health=99.960 stress=0.1401 age=1 posture=balanced alive=True
```

驱动代码：`bridge/loop.py::_step_organism`（**不含 `env.tick()`**，RNG 隔离）。

#### 四项要求验收结果

| 要求 | 结果 | 证据 |
|---|---|---|
| zone Entity → `Validator` 可识别 | ✅ | `location:zone_00/01/02` 全部可 `get_entity`，`type=location` |
| organism target → 正确校验 | ✅ | `organism:org_000001` 可解析，`type=organism` |
| 非法 target → `INVALID_TARGET` | ⚠️ **只覆盖"不存在"这一层** | 见下 |
| 真实 Host 对象 → 不进入执行路径 | ✅ | 状态库实体类型只有 `food / location / organism / sandbox_process`，**无 `host`** |

补充：视野内 12 个实体 **0 个**不可解析 —— 不存在"看得见但动不了"。

注册表实测：只注册 4 个工具；`organism.reproduce` / `filesystem.read` / `organism.fly`
一律 `TOOL_NOT_FOUND`；`action_type=finish` → `ok=True` → 走 `apply_fallback`。

#### ⚠️ 缺口：目标**类型**不符时不进 `INVALID_TARGET`（**已修复，见 §21.13**）

实测（`Validator` 单独看）：

```
organism.move → food:000004          ok=True    ← 类型不符，Validator 放行
organism.move → organism:org_000001  ok=True    ← 同上
organism.eat  → location:zone_01     ok=True    ← 同上
organism.eat  → sandbox_process:...  ok=True    ← 同上
organism.move → location:zone_99     ok=False   INVALID_TARGET  ← 只因为不存在
organism.eat  → food:999999          ok=False   INVALID_TARGET  ← 只因为不存在
organism.eat  → host:h1              ok=False   INVALID_TARGET  ← 只因为不存在
```

**根因**（两处，都是既有设计，不是本次引入）：

1. `ldm/executor/validator.py::_check_target` 的**类型检查硬编码**给文件系统工具：

   ```python
   _FS_TOOL_IDS = ("filesystem.read", "filesystem.list")
   if spec.tool_id in _FS_TOOL_IDS and entity.type not in ("file", "directory"):
       return False, ("INVALID_TARGET", ...)
   ```

2. `ldm/core/schemas/tool_spec.py::ToolSpec` **没有目标类型字段**
   （只有 `tool_id / description / parameters / permissions / risk_level / version`）
   → organism 工具**无法声明**"move 要 location、eat 要 food"。

于是类型校验落到了 **handler 层**（`bridge/actions.py` 的 handler），
返回 `success=False` + `error="... expects a location target"`，
**不是** `INVALID_TARGET`。这一设计有 3 个测试**明确锁着**：

```
test_move_with_a_non_location_target_is_rejected   assert verdict.ok  # 实体存在，Validator 放行
test_eat_with_a_non_food_target_is_rejected        assert verdict.ok
test_move_to_a_zone_outside_the_view_is_rejected   assert verdict.ok  # 存在但不在视野
```

**结论**：目标有效性实际有**三层**，不是一层：

```
① 存在   → Validator → INVALID_TARGET            ✅ 已实现
② 类型对 → handler   → success=False + error      ⚠️ 不是 INVALID_TARGET
③ 在视野 → handler   → success=False + error      ⚠️ 不是 INVALID_TARGET
```

后两层**不会让错误状态落进世界**（handler 拒绝 → `apply_fallback` → idle），
但**模型拿不到 `INVALID_TARGET` 这个信号**。

→ **待用户裁定**：是否把类型校验上移到 `Validator`（给 `ToolSpec` 加 `target_types`
字段，`_check_target` 通用化）。代价：动 `ldm/`（脑）+ 改写上面 3 个测试。本次**未动**。

> ✅ **用户已裁定并落地（2026-09-22）：** 采用**纯加法**方案上移类型校验到 `Validator`，
> 三个测试中两个改写为断言 `INVALID_TARGET`。详见 **§21.13 缺口 1**。

#### 四条验收标准的自动化覆盖（全部有测试，全过）

| 验收 | 覆盖测试 |
|---|---|
| `life/` = CLEAN | `soft_environment/tests/test_budget.py::test_life_baseline_still_clean` |
| `population=0` = `54e7f83aa72039a0` | `bridge/tests/test_loop.py::test_population_zero_anchor_is_unchanged` |
| 无 organism 场景行为基线不变 | 同上 + `test_soft_environment_does_not_import_bridge_or_life` |
| snapshot / restore = MATCH | `bridge/tests/test_loop.py::test_q10_restore_still_matches`（指纹 + `events.jsonl` 逐行） |

实测复核（本次）：

```
life/ 冻结            [CLEAN] 12 文件 sha256 全匹配
population=0 锚点     54e7f83aa72039a0  MATCH
                      tick=1000 food=70 proc=40 organisms=0 event_seq=463
不 import bridge      54e7f83aa72039a0 463 70 40
先 import bridge      54e7f83aa72039a0 463 70 40   ← 加载 bridge 零影响
verify --ticks 1000   MATCH
bridge 测试           31 + 54 全过；全量 668 全过
```

#### ⚠️ 裁定 4 的冲突（**已由 §21.13 缺口 2 解决**）

用户同时锁定两件事：

```
裁定 4：abundance_multiplier → 默认 OFF
验收：  population=0 = 54e7f83aa72039a0（不变）
```

**这两条做不到同时成立**。实测：

```
现状（abundance 生效） : 54e7f83aa72039a0
abundance 关闭         : 1e235c28a81a9bcc     ← 锚点变了
```

而且 `abundance_multiplier` **不是"可关的实验变量"，它无条件生效**：
`resources.spawn_multiplier` 直接 `abundance_multiplier(...) * pressure_multiplier(...)`，
没有开关。基线里它实际把生成率压到 **0.375**（tick 800 时 abundance=0.625）。

→ **本次按"锚点不动"执行，没有落地裁定 4**。需要用户裁定：是保锚点（abundance 保持 ON），
还是落实"默认 OFF"（锚点改为 `1e235c28a81a9bcc`）。

> ✅ **用户已裁定并落地（2026-09-22）：** 落实"默认 OFF"，**不为保住旧 fingerprint 违背世界规则**。
> `54e7f83aa72039a0` 降级为 legacy 锚点，`1e235c28a81a9bcc` 立为当前世界规则锚点。
> 详见 **§21.13 缺口 2**。

---

### 21.13 缺口落地：Validator 目标类型校验 + `abundance_multiplier` 默认 OFF（2026-09-22 完成并实测）

用户裁定：**不要继续保留这两个矛盾，直接按最终世界规则定。**

```
缺口 1 ✅ Validator 增加 organism target 类型校验
缺口 2 ✅ abundance_multiplier 默认 OFF
       ✅ 54e7f83aa72039a0 保留为 legacy baseline
       ✅ 1e235c28a81a9bcc 成为新的当前世界规则 baseline
```

#### 缺口 1 落地：`TARGET_TYPE_BY_TOOL`（**纯加法**，不重构 Validator）

用户明确要求采用之前已允许的纯加法方案。改动三处，**不动 `Validator` 的既有结构**：

**① `ldm/core/schemas/tool_spec.py` —— `ToolSpec` 加字段（纯加法，向后兼容）**

```python
target_types: List[str] = Field(default_factory=list)
```

空列表 = 不约束（旧工具行为逐字节不变）。

**② `bridge/actions.py` —— 新增单一真相源**

```python
TARGET_TYPE_BY_TOOL: dict[str, tuple[str, ...]] = {
    "organism.search": (),                          # 不约束
    "organism.move":   (zones.LOCATION_TYPE,),      # 只能 location
    "organism.eat":    (FOOD_TYPE,),                # 只能 food
    "organism.rest":   (),                          # 不约束
    "organism.reproduce": (),                       # 未启用，占位
}
```

`_spec()` 里 `target_types=list(TARGET_TYPE_BY_TOOL[tool_id])` 透传给 `ToolSpec`。

**③ `ldm/executor/validator.py` —— `_check_target` 加一个通用分支**

紧跟既有 `_FS_TOOL_IDS` 检查之后：

```python
if spec.target_types and entity.type not in spec.target_types:
    return False, ("INVALID_TARGET",
                   f"{spec.tool_id} expects target type in {list(spec.target_types)}, "
                   f"got type '{entity.type}'")
```

`_FS_TOOL_IDS` 分支**原样保留**（`filesystem.read/list` 继续走它，不受影响）。

#### 修复前后对照（实测）

```
                                    修复前              修复后
organism.move → food:000004         ok=True             INVALID_TARGET
organism.move → organism:org_000001 ok=True             INVALID_TARGET
organism.eat  → location:zone_01    ok=True             INVALID_TARGET
organism.eat  → sandbox_process:... ok=True             INVALID_TARGET
organism.move → location:zone_99    INVALID_TARGET      INVALID_TARGET（不存在）
organism.eat  → food:999999         INVALID_TARGET      INVALID_TARGET（不存在）
organism.eat  → host:h1             INVALID_TARGET      INVALID_TARGET（不存在）
合法路径 organism.move → location:zone_01  ok=True      ok=True（未误伤）
合法路径 organism.eat  → food:000004       ok=True      ok=True（未误伤）
```

**7/7 非法目标全部返回 `INVALID_TARGET`；合法路径零误伤。**

#### 三层目标有效性（修复后）

```
① 存在   → Validator → INVALID_TARGET            ✅ 已实现
② 类型对 → Validator → INVALID_TARGET            ✅ 本次上移（原在 handler）
③ 在视野 → handler   → success=False + error      ◀ 保持在 handler（是"世界规则"，不是"格式错误"）
```

第 ③ 层**故意留在 handler**：目标类型错是"模型输出了不合法的东西"（该给结构化反馈），
目标不在视野是"世界规则不允许"（该在效果层体现），两者语义不同。

#### 测试改动（**这是用户授权的破坏性改动**）

```
test_move_with_a_non_location_target_is_rejected  → test_move_with_a_non_location_target_is_invalid_target
test_eat_with_a_non_food_target_is_rejected       → test_eat_with_a_non_food_target_is_invalid_target
```

两条改写为断言 `not verdict.ok` / `verdict.code == "INVALID_TARGET"` / `"expects target type" in verdict.reason` / `result is None`。

新增两条一致性测试（防止声明与实现脱节）：

```
test_every_organism_tool_declares_its_target_type   # TARGET_TYPE_BY_TOOL 键集 == TOOL_SPECS 键集
                                                    # 且每个 spec.target_types == list(声明)
test_target_types_match_the_real_entity_types       # 声明类型 ⊆ {food, sandbox_process, organism, location}
```

#### 缺口 2 落地：`abundance_feedback` 开关（默认 OFF）

世界规则是 **`资源减少 → 稀缺 → 竞争加剧`**，**不是** `资源减少 → 环境自动补充`。
所以不是"少一个优化"，而是**默认打开就违背已定世界规则**。

**① `soft_environment/config.py` —— `SpawnConfig` 加开关 + 登记双锚点**

```python
class SpawnConfig:
    ...
    abundance_feedback: bool = False   # 默认 OFF

# 模块级单一真相源
NO_ORGANISM_FINGERPRINT_ABUNDANCE_ON = "54e7f83aa72039a0"   # legacy：旧世界规则
NO_ORGANISM_FINGERPRINT = "1e235c28a81a9bcc"                # 当前正式世界规则
```

**② `soft_environment/resources.py` —— `spawn_multiplier` 把 abundance 变成可选**

```python
def spawn_multiplier(state, cfg):
    m = pressure_multiplier(state, cfg)
    if cfg.spawn.abundance_feedback:                       # ← 新增开关
        m *= abundance_multiplier(food_abundance(state, cfg), cfg.spawn)
    return m
```

`pressure_multiplier` **不受影响**（压力闸门照旧）。

#### 双基线方案（**核心目的：把"世界规则版本变更"与"代码回归"分开**）

```
                 abundance_feedback   population=0 指纹        2a-view 指纹
当前世界规则          False            1e235c28a81a9bcc      acb2806b6194227c
legacy（旧规则）      True             54e7f83aa72039a0      363c64f3d668156d
```

以后看到 fingerprint 变了，判据明确：

```
落在 legacy 锚点 → 是 `abundance_feedback` 被打开了（世界规则版本不同）
两条都不落       → 才是代码回归
```

实测确认：`abundance_feedback=True` 精确复现 `54e7f83aa72039a0`（= 旧登记值），
说明**旧值确实是"同一份代码 + 旧开关"**，不是巧合。

#### 测试改动（缺口 2）

七个测试文件原本各写一份 `NO_ORGANISM_FINGERPRINT = "54e7f83aa72039a0"` 字面量，
全部改为从 `soft_environment.config` **import**（单一真相源）：

```
bridge/tests/test_host.py
bridge/tests/test_loop.py
bridge/tests/test_organism.py
bridge/tests/test_sensor.py
soft_environment/tests/test_budget.py
soft_environment/tests/test_measured.py
```

`test_budget.py` 新增 5 条双基线登记测试：

```
test_abundance_feedback_defaults_to_off              # 默认必须 OFF（硬约束）
test_current_world_rules_baseline_is_reproducible    # OFF → 1e235c28a81a9bcc
test_legacy_baseline_abundance_on_is_reproducible    # ON  → 54e7f83aa72039a0
test_the_two_baselines_are_actually_different        # 两条必须不同（否则开关是死代码）
test_legacy_2a_view_baseline_is_reproducible         # 2a-view legacy 锚点
```

`test_the_two_baselines_are_actually_different` 兼作**开关接通性证明**：
若有人删掉 `resources.py` 里的 `if cfg.spawn.abundance_feedback:`，两条锚点塌缩成一条，该测试立刻炸。

#### 四项 3.4 验收复核（缺口 2 之后重跑，全过）

```
[1] life/ 冻结            [CLEAN] 12 文件 sha256 全匹配
[2] population=0 锚点     1e235c28a81a9bcc  MATCH   ← 按裁定 4 **预期变更**（不是回归）
[3] 无 organism 行为基线  test_budget.py 31 项全过
[4] snapshot/restore      MATCH  tick=1000 food=105 proc=31
                          连续 3953cb16a105bf75685d7be1cf277dbc
                          恢复 3953cb16a105bf75685d7be1cf277dbc（逐位一致）
全量测试                   675 全过（bridge actions 56 项全过）
```

> ⚠️ **注意 [2] 的口径**：`population=0` 锚点从 `54e7f83aa72039a0` 变为 `1e235c28a81a9bcc`
> 是**世界规则版本变更的预期结果**，不是代码回归。测试已改为从 `config` 读常量，自动跟随。

---

### 21.14 Phase 3.5 交付：Life Trace 完整行为链（2026-09-22 完成并实测）

用户口径：

> **这一步只做**：`Organism → 每次决策/行动 → 现有 life_trace → 记录完整行为链`
> **不要新建第二套日志。** 三个日志职责分离，边界不要破坏。

#### 只扩 schema，不建第二套日志

```
life_trace.jsonl   生物行为历史      ← 本次扩展的就是它
events.jsonl       世界事件历史      ← 未动
snapshot/          可恢复状态        ← 未动
```

#### 行 schema（`life_trace`）

```
基础块（Phase 2a 就有，一字不改）
  tick  organism_id  generation  energy  health  stress  hunger  age  location

行为链块（3.5 新增，**只在挂了 runtime 时出现**）
  observation         3.2 的 OrganismObservation（self / environment / nearby）
  decision            Decision.model_dump(mode="json")
  validation          Validator 的 Verdict
  executed_action     实际跑到的工具；None = 没走工具（回退 / finish）
  observation_result  Executor 的 Observation（success / error / data）
  life_behavior       物理上真的做了哪个 life 行为（含回退的 idle）
  fallback            这一 tick 是不是回退
  energy_before/after   health_before/after
  action_cost         动作的固有代谢代价 = -BEHAVIOR_SPECS[b].energy
  brain_cost          决策的计算成本（计划 §3 C5）；规则策略 0.0，由策略自报
  state_delta         本次 tick 的差分（含 location_from / location_to / moved）
  suspicion  alive  death_cause
```

`energy` == `energy_after`、`health` == `health_after`：**刻意保留的兼容别名**
（Phase 2a 的读取方与测试仍在用）。两处同源，不是各算一份。

#### 接线点：引擎驱动生物，runtime 提供行为链

```
SimulationEngine.step()
  env.tick()                    ← 唯一消耗 RNG 的地方
  _drive_organisms()            ← 每 tick 都调，**与 trajectory_every 无关**
      rt.step_organism()        ← 不含 env.tick()，不消耗 RNG
      rt.trace_fields()         ← 行为链投影
  _record(info, traces)         ← 合并进 life_trace 行（降采样闸门在这一层）
```

引擎用**鸭子类型**驱动 runtime，只要求三个名字：

```
runtime.organism_id / runtime.step_organism() / runtime.trace_fields()
```

**引擎刻意不 import `bridge.loop`** —— 于是纯软环境路径 `simulation.cli verify`
仍然不拉起 `ldm` / `life` / `torch`（有子进程测试锁着）。

`trace_fields()` 只给**行为链**，`tick` / `organism_id` / `generation` / tick 结束状态块
由引擎提供 —— 两边各写一份早晚漂掉。

#### ⚠️ 一个真 bug：墙钟泄漏进台账

`Observation.timestamp` 是 `datetime.utcnow()`。它一进 `life_trace`，
**第 4 条验收当场失效** —— 实测同一快照恢复后跑出的行与连续跑**只有这一列不同**。

修法与 `sampled_at`（裁定 6）**同一类问题、同一条纪律**：可复现的台账里不放墙钟。
`trace_fields()` 里 `_strip_wallclock()` 剥掉它。逻辑时间已经在 `tick` 里，墙钟没有信息量。

> 教训：**新加的字段要过一遍"它是不是墙钟"。** 这类泄漏不会报错，
> 只在"逐位比对"时暴露，而它恰好是确定性路线的核心验收。

#### 六条硬验收（用户 2026-09-21 定）实测结果

| 验收 | 结果 | 证据 |
|---|---|---|
| 1. 不影响 `population=0` 基线 | ✅ | `test_population_zero_anchor_is_untouched`；锚点 `1e235c28a81a9bcc` |
| 2. `life/` = CLEAN | ✅ | `test_life_baseline_still_clean`（12 文件 sha256 全匹配） |
| 3. 不消耗 Environment RNG | ✅ | `test_driving_the_organism_consumes_no_rng`（有牙齿）<br>`test_attaching_an_organism_does_not_disturb_the_world_rng_stream` |
| 4. restore 后 Life Trace 与连续运行一致 | ✅ | `test_life_trace_is_identical_after_restore`（200 行**逐行相同**） |
| 5. action / result / state delta 可完整对应 | ✅ | `test_action_result_and_state_delta_line_up` 等 4 条 |
| 6. 降采样只影响记录频率 | ✅ | `test_trajectory_every_only_changes_how_many_rows_are_written` |

#### 第 6 条的实测（用户点名要测的三档）

`population=1` / seed=0 / 300 tick：

```
trajectory_every     WorldState 指纹      OrganismState      RNG      life_trace 行数
       1         8a805e57a598fa55     energy=56.4830     一致        300
      10         8a805e57a598fa55     energy=56.4830     一致         30
     100         8a805e57a598fa55     energy=56.4830     一致          3
```

**三档的 `WorldState` / `OrganismState` / `RNG` 完全一致，差别只有行数。**

补一条更强的：`test_downsampled_rows_are_a_subsequence_of_the_full_trace` ——
`every=10` 的**每一行**都必须与 `every=1` 里同一 tick 的行**完全相同**。
降采样是"同一份记录的抽样"，不是"另一种记录"。

#### ⚠️ `_history` 不进快照（第 4 条的隐藏前提）

`OrganismRuntime._history` 住在 bridge，不进 `SoftWorldState` 快照。
`survive_policy` **不读 history**，所以第 4 条在默认策略下天然成立。
但 Phase 4 的 LDM **会读** —— 那时恢复后会看到不同的 context → 决策分叉。

已备好补丁（不是等它炸）：

```
simulation.engine.read_life_trace(path, organism_id, last)   ← 读回行为历史
bridge.loop.history_from_trace(rows, n)                      ← 转成数据集格式
OrganismRuntime(..., history_seed=[...])                     ← 喂回去
```

这正是"`life_trace` = 生物行为历史"的**可执行含义**：行为历史在日志里，
内存里那份只是缓存。`test_history_can_be_rebuilt_from_the_trace` 用
一个真的读 history 的策略证明：不喂会分叉（history 长度 0），喂了就不分叉（8）。

#### 死亡 tick 也要有一行

Phase 2a 的规则是"死的不记"（那时没有死亡机制，等于死代码）。
3.5 起：**有行为链的行照记** —— 那一 tick 生物确实做了事然后死了。
`test_the_death_tick_is_recorded`（`organism_lifespan=5` → 5 行，最后一行
`alive=False` / `death_cause=AGE_LIMIT` / `executed_action` 非空）。

未挂 runtime 时沿用老规则，所以 **Phase 2a 路径逐字节不变**
（`test_a_row_without_a_runtime_keeps_the_phase2a_shape`）。

#### 磁盘成本（实测，`population=1`，1000 tick）

```
trajectory_every=1    1327 B/tick·个体   （Phase 2a 的 state-only 行是 146 B/tick）
trajectory_every=10    133 B/tick·个体
```

行为链让每行涨了约 **9 倍** —— 所以 `trajectory_every` 这个旋钮比 Phase 2a 时更重要。
推算 100k tick：`every=1` ≈ 133 MB/个体，`every=10` ≈ 13 MB/个体。

#### 改动清单

| 文件 | 改动 |
|---|---|
| `bridge/actions.py` | effect 里加 `action_cost`（三处）；新增 `action_cost(behavior)` 读 `BEHAVIOR_SPECS` |
| `bridge/loop.py` | `_step_organism()` 捕获 before/after + `brain_cost`/`state_delta`/`executed_action`；新增 `step_organism()` / `trace_fields()` / `history_from_trace()` / `state_vector()` / `state_delta()`；`_dump()` 走 `mode="json"`；`_strip_wallclock()`；`history_seed` 参数 |
| `simulation/engine.py` | `attach_organism()` / `organisms` / `_drive_organisms()`；`step()` 驱动生物；`_record(info, traces)` 合并行为链；`read_life_trace()` |
| `simulation/tests/test_life_trace.py` | **新，21 项** |

测试 **675 → 696**。

---

### 21.15 Phase 3.6 交付：单生物 E2E（2026-09-22 完成并实测）

用户口径：

> 3.6 的本质不是"给 `SimulationEngine` 加一个 organism"，而是证明
> **OrganismRuntime 真的进入世界 → 真的感知 → 真的做决定 → 真的过验证器 →
> 真的执行 → 真的调用冻结 `life` → 真的改状态 → 真的留台账 → 真的可 restore →
> 真的能继续活下去**。
> 如果其中任何一步通过"测试专用捷径"实现，都不要算 3.6 完成。

#### Step 1：实际接口（不猜）

```
SimulationEngine(env, cfg)
  .step()                    env.tick() → _drive_organisms() → _record(info, traces)
  .attach_organism(runtime)  鸭子类型：organism_id / step_organism() / trace_fields()
  .organisms                 只读视图
  .file_stats() .summary() .close()
  SnapshotStore(root).save(env) / .load(path)
verify_restore(cfg, ticks, split) -> {"match": bool}

OrganismRuntime(env, organism_id, policy, jitter_amplitude, sensor_radius,
                goal, max_history, history_seed)
  .step()          = env.tick() + _step_organism()      ← 引擎**不用**它
  .step_organism() = 不含 env.tick()，不消耗 RNG         ← 引擎用这个
  .trace_fields()  行为链投影
  .history / .steps / .record / .summary() / .close()

SoftEnvironment  .start(cfg) .restore(blob) .tick() .run(n)
                 .snapshot() -> bytes  .fingerprint()  .state
```

**⚠️ 一处与用户清单不符的核实结果**：`simulation/dispatcher.py` **不存在**。
计划 §10.2 与 `simulation/__init__.py` 都明写它是 **Phase 5** 的文件
（`ldm/agent/scheduler.py` 是任务队列调度器，tick 调度器另起名 `dispatcher.py`）。
3.6 的 tick 调度实际由 `SimulationEngine.step()` 承担。
**没有为了对齐清单去造一个空壳文件。**

#### Step 2：`attach_organism` 补的两条语义

```
同一个 runtime 对象再挂一次   → 静默忽略（幂等）
另一个 runtime 用同一个 oid  → 抛 ValueError
```

第二条必须是**错误**而不是忽略：两个不同策略的 runtime 抢一个生物，
静默忽略一个 = 实验跑的不是你以为的那个策略。

#### Step 3：驱动接线（3.5 已建，3.6 验证）

```
SimulationEngine.step()
  env.tick()             ← Environment RNG 的唯一消耗点
  _drive_organisms()     ← 每 tick 都调，与 trajectory_every 无关
  _record(info, traces)
```

#### 顺手修掉的一个真问题：死后 `steps` 无界增长

`_step_organism()` 在生物已死时每 tick 追加一条 `{"skipped": "dead"}`。
长跑里"死在第 5 tick、跑到第 100000 tick"会堆 100000 条一模一样的记录 ——
纯内存泄漏且零信息量。改为**只在第一次发现已死时留一条**。

#### ⚠️ 又一处措辞纠错：`health` **会**下降

我最初写了一条"没有伤害来源，health 就不会掉"的测试 —— **它是错的**。
`consume(-0.06)` / `adapt(-0.04)` 本身带负 health，单个动作确实掉血。
准确的说法是**有界震荡**。实测（seed=0 / population=1 / 默认策略）：

```
   300 tick   health ∈ [98.92, 100.00]   净漂移 -1.00（起步满血，增益被 health_max 夹掉）
  5000 tick   health ∈ [86.58, 100.00]   仍存活
 20000 tick   health ∈ [82.68, 100.00]   仍存活，age=20000，death_cause=None
```

→ **§21.10 的"`HEALTH_ZERO` 结构性不可达"在 E2E 层依然成立**，
但它的形态是"高位有界震荡"，不是"永不下降"。措辞已按实测改正。

#### ⚠️ 另一处口径纠错：能量变化不等于 `spec.energy`

`life.Organism.step()` 的真实公式是

```
gain         = spec.resource_gain * gain_mult * host.resource * (1 + knowledge_gain_bonus * knowledge)
raw          = spec.energy + gain - cfg.metabolism
energy_after = min(energy_max, energy_before + raw)
```

`metabolism = 0.18`，所以 `idle` 的 `state_delta.energy` 是 **-0.48**（不是 -0.30）。
测试里**全部现算**（从 `life.config` 取常数），**不复制数字** ——
顺带把 `energy_max` / `health_max` 的夹取一起验证了。

`eat` 是唯一一处 bridge 显式覆盖 `life` 数值的地方（计划 §3 C5：`EAT: food.energy`），
`state_delta.energy == min(energy_max, before + food_energy - metabolism) - before`。

#### 8 条硬验收实测

| # | 验收 | 结果 | 证据 |
|---|---|---|---|
| A1 | Single Organism Actually Runs | ✅ | 100 tick 真实决策/动作/行为/状态变化；`test_a1_*` |
| A2 | Action Chain Is Closed | ✅ | 四类动作各自穿过 Validator→Executor→life；`test_a2_*` |
| A3 | Trace Is Complete | ✅ | 同 tick 全套字段且互相对应；`test_a3_*` |
| A4 | Death Is Terminal | ✅ | `lifespan=5` → 5 行，末行 `alive=False`/`AGE_LIMIT`；死后零动作零状态变动 |
| A5 | No Environment RNG Contamination | ✅ | 生物路径 0 随机数；`population=0/1` RNG 流相同；**源码级**证明 `bridge/loop.py` 无随机源 |
| A6 | Restore Is Bitwise Reproducible | ✅ | 5 个维度**逐字段**比较，`trace sha256` 相同 |
| A7 | Downsampling Is Recording-Only | ✅ | 三档 WorldState/OrganismState/RNG/执行路径全一致，只改行数 |
| A8 | Legacy Path Zero Regression | ✅ | 锚点未动、2a 路径逐字节同形、`verify_restore` MATCH、`life/` CLEAN |

#### 第 11 节：行为历史重建（3.5 发现、3.6 正式锁死）

`OrganismRuntime._history` 不进快照。测试用**两条互补的断言**锁死：

```
① 不喂 history_seed → 真的分叉（证明这条测试有牙齿，history 确实参与决策）
② 喂 history_seed   → 逐字段一致（history / OrganismState / life_trace / 指纹）
```

通道：`read_life_trace` → `history_from_trace` → `OrganismRuntime(history_seed=...)`。
这就是"`life_trace` = 生物行为历史"的可执行含义：**历史在日志里，内存那份只是缓存。**

#### 验收报告数据（spec §20 要求）

```
测试总数        763（3.5 的 696 → +67）
新增测试        67 = e2e 39 + restore 12 + determinism 16

population=0 fingerprint   1e235c28a81a9bcc   （与登记值一致）

population=1（100 tick）
  tick 100 / energy 56.1620 / health 99.4000 / alive True / death_cause None
  fingerprint 73f82ded36b56dab / trace 100 行

trajectory_every   WorldState fp        energy     RNG(sha256 前10)   trace 行数
       1        8a805e57a598fa55     56.4830      7bb87ebe52          300
      10        8a805e57a598fa55     56.4830      7bb87ebe52           30
     100        8a805e57a598fa55     56.4830      7bb87ebe52            3

snapshot/restore（0→200 vs 0→100→restore→200）
  连续 trace sha256  6a5b25e096700b8629d116ea564cf39868846ad181d4d3856047f3ba581ffeac
  恢复 trace sha256  6a5b25e096700b8629d116ea564cf39868846ad181d4d3856047f3ba581ffeac
  match True / fingerprint match True

life/ freeze verify   CLEAN（12 文件全部 sha256 匹配）
```

#### 测试组织（spec §18）

```
simulation/tests/_rig.py                     共享夹具（下划线开头 → 不被收集）
simulation/tests/test_organism_e2e.py        39 项  A1/A2/A3/A4/A8 + attach + state_delta
simulation/tests/test_organism_restore.py    12 项  A6 + 行为历史重建
simulation/tests/test_organism_determinism.py 16 项 A5/A7 + 跨进程可复现
```

夹具纪律：**不 mock、不预测答案、不重复实现指纹/快照/RNG 读法**，
注入的强制策略照样要过 `Validator` 与 `Executor`。

#### 改动清单

| 文件 | 改动 |
|---|---|
| `simulation/engine.py` | `attach_organism()` 补两条去重语义（同对象幂等 / 同 oid 报错） |
| `bridge/loop.py` | 死后 `steps` 只在首次追加（修内存泄漏） |
| `simulation/tests/_rig.py` | **新**，共享夹具 + 5 个确定性策略 |
| `simulation/tests/test_organism_e2e.py` | **新，39 项** |
| `simulation/tests/test_organism_restore.py` | **新，12 项** |
| `simulation/tests/test_organism_determinism.py` | **新，16 项** |

**没有新建 `organism/` / `evolution/`，没有第二套日志，`life/` 一个字节没动。**

---

### 21.16 Phase 3.6 加固：死亡 terminal 与 restore history（2026-09-22）

用户点名审查两处最容易"测试看起来全绿、下一阶段 LDM 一接入就分叉"的地方：

```
① 死亡后的 terminal 行为
② restore 后 history 是否**真正喂回** Runtime
```

两处都查出了**真实结构性缺陷**（不是"文档没说清"，是代码有洞）。以下为定位、
根因、修法与有牙齿的证据。

#### 缺陷 1：`trace_fields()` 从**可变缓冲**反推"这一 tick 有没有行为"

原实现：

```python
if not self.steps:            # ← 从缓冲反推
    return None
r = self.steps[-1]
if r.get("skipped"):          # ← 靠"末条是不是 skip 记录"判断已死
    return None
```

`steps` 是**无界可变 list**。长跑必然要给它加上界（LDM 每行含完整
`observation` + `decision` + `validation`，体积不小）。一旦有界缓冲把
"死后那条 skip 记录"挤掉，`steps[-1]` 就落回**死前那行真实记录**。

实测（修复前）：

```
死后驱动一次            -> trace_fields() = None            ✅ 正确
把尾部 skip 裁掉        -> trace_fields() 吐出：
     executed_action='organism.search'
     life_behavior='adapt'
     alive=False   death_cause='AGE_LIMIT'
```

**死生物在一个什么都没做的 tick 上，吐出"我搜索了并死于寿命"的陈旧台账。**
该缺陷不抛异常、不破坏任何既有测试 —— 只在"长跑 + 有界缓冲"下显形，
正是用户担心的那一类。

**修法**：投影**由 `_step_organism()` 当场写定**，不再从缓冲反推。

```python
_last_trace: dict | None = None          # 新字段

def _step_organism(self):
    self._last_trace = None              # 先清空：跳过/异常都稳定为 None
    ...
    self.steps.append(record)
    self._last_trace = self._trace_row(record)   # 当场写定
    ...

def trace_fields(self):
    return self._last_trace              # 只读缓存，不碰 steps
```

顺带把投影抽成 `_trace_row()`（一次算好，不反复反推）。

#### 缺陷 2：history 回喂**只存在于测试里**，生产侧没有入口

3.5/3.6 建立了通道 `life_trace → read_life_trace → history_from_trace → history_seed`，
但**只有测试自己在拼这条链**：

```python
# 修复前，test_organism_restore.py 里手搓
rows = read_life_trace(first.trace_path, oid, last=first.runtime.max_history)
seed = bl.history_from_trace(rows, first.runtime.max_history)
rig = OrganismRig.resume(env, oid, ..., history_seed=seed)
```

**测的是一个平行实现。** Phase 4 会走的路是 `SoftEnvironment.restore(blob)` +
`OrganismRuntime(env=..., organism_id=...)` —— 那条路 history 为空，
生产坏了测试照样全绿。这就是"测试全绿、LDM 一接入就分叉"的典型形态。

**修法**：把整条链封成**唯一正确入口**，让"对的那条路"变成"最容易走的那条路"。

```python
# bridge/loop.py —— 纯函数，不碰 IO
runtime_from_trace(env, organism_id, rows, *, policy, max_history, **kw)

# simulation/engine.py —— IO 版包装（局部 import bridge.loop，不破坏隔离）
SimulationEngine.resume_organism(trace_path, *, organism_id=None,
                                 policy=None, max_history=8, **kw)
    read_life_trace → runtime_from_trace → attach_organism → return runtime
```

同时把 `OrganismRig.resume()` 改为**走生产入口**（`seed_history=True`），
测试不再自己拼链。`seed_history=False` 保留为**故意走错路**，只用于证明
"不喂 history 真的会分叉"（即这组测试有牙齿）。

#### 有牙齿的证据（引擎层 A/B，split=100，共 200 tick）

| 路径 | history 条数 | 恢复段行为 == 基准尾段 | 最终指纹 == 基准 |
|---|---|---|---|
| **生产入口** `engine.resume_organism()` | **8** | **True** | **True** |
| 裸构造 `OrganismRuntime(env=...)` | **0** | False | False |

> 裸构造那条：**看起来能跑、不报错**，但世界状态与连续跑已经不一致。

#### 新增测试（9 项，全部有牙齿）

| 文件 | 新增 |
|---|---|
| `test_organism_e2e.py` | `test_a4_trace_fields_never_re_derives_from_the_step_buffer`（裁缓冲后必须仍为 `None`）<br>`test_a4_trace_fields_is_written_by_the_step_not_read_from_a_buffer`（**源码级锁**：`trace_fields()` 不许出现 `self.steps`）<br>`test_a4_dead_organism_stops_consuming_the_trace_and_its_state_is_frozen` |
| `test_organism_restore.py` | `test_resume_organism_feeds_the_history_automatically`<br>`test_resume_organism_reproduces_the_continuous_run`（不手工喂任何东西）<br>`test_resume_organism_infers_the_only_organism`<br>`test_resume_organism_on_a_missing_trace_is_a_fresh_start`<br>`test_resume_organism_refuses_a_world_without_organisms`<br>`test_resume_organism_is_pure_with_respect_to_the_world` |

#### 验收复核（加固之后重跑，全过）

```
[1] population=0 fingerprint  1e235c28a81a9bcc      == 登记值  OK
[2] population=1 (100t)       energy=56.1620 health=99.4000 alive=True trace=100 行
[3] trajectory_every 三档      fp/energy/RNG 三档完全一致，rows = 300 / 30 / 3
[4] 死亡 terminal             tick=5 死，AGE_LIMIT；死后 50 tick 状态冻结、台账未增、世界照走
[5] 死后陈旧台账              裁剪 steps 后 trace_fields() 仍为 None；源码不含 self.steps
[6] restore history           生产入口 history=8 且与基准一致；裸构造 history=0 且分叉
[7] snapshot/restore          trace sha256 = 6a5b25e096700b86… 前后相同；fp 相同
[8] life/ freeze verify       CLEAN（12 文件 sha256 全匹配）
```

**测试 763 → 772，全量 EXIT=0。**

#### 一个方法论提醒（值得记住）

加固时我自己的**验证脚本**踩了两次坑，都是"比较口径"错，不是代码错：

1. 造"连续跑基准"时在 split 点**又挂了一个新 runtime**（history 为空）
   → 基准本身就是错的那条路，结论整个反过来；
2. 报告脚本**复用目录**，第 6 节和第 7 节往同一个 `life_trace.jsonl` 追加
   → `trace sha256` 比的是 400 行 vs 200 行，误报"不一致"。

> 教训：**验证脚本本身也要审。** 比较两个东西之前，先确认它们
> ① 同口径、② 互不污染。否则会得出与事实相反的结论，并去"修"没坏的代码。

---

### 21.17 裁定 5 落地：Food 轻量逻辑资源 + 真实读数单入口（2026-09-22）

用户 2026-09-21 锁定：

```
裁定 5  Food        → 轻量逻辑资源
        真实进程    → VM 外生观测 → Record / Replay
                    → **不直接成为可伪造世界状态**
```

**此前状态：裁定 5 只写在 `measured.py` 的 docstring 里，没有任何自动化锁。**
本次把它拆成三条可验证断言并全部锁上。

#### 三条断言的核实结果

| 断言 | 核实 | 证据 |
|---|---|---|
| ① `Food` 是纯内存逻辑资源 | ✅ | 字段恰为 `{id, energy, location, spawn_tick, expires_at, alive}`；无 `path`/`inode`/`mtime` |
| ② 世界对象不含真实身份 | ✅ | `SandboxProcess` 字段恰为 `{id, cpu_cost, memory_cost, location, spawn_tick, expires_at, alive}`；id 形如 `proc_000001` |
| ③ 真实读数只有一个入口 | ✅ | `st.measured` 全仓**只有一处写入**（`environment.py:206`）；`none` 模式下 `measured` 不进 `to_dict()` |

#### 关键代码事实（本次实测确认）

```
ID 生成    state.next_id(kind) → f"{kind}_{n:06d}"
           计数器在 state.counters 里，**进快照** → restore 后序列继续，不撞车
           实测：counters = {'food': 27, 'proc': 14}（run 50 tick）

tick()     九步固定顺序，**从不调用 Governor**
           外生输入只写 st.measured / st.measured_cursor，不消耗 RNG

measured   字段恰为 {tick, cpu_pct, mem_used_frac, mem_used_mb, mem_total_mb,
                     disk_used_frac, disk_used_gb, disk_total_gb, proc_count, sampled_at}
           全是**聚合量**，无 PID / inode / mtime
           sampled_at 是唯一墙钟字段，**不进指纹**（裁定 6）

none 模式  st.measured is None 且 `measured` 不出现在 state.to_dict()
           → 与 Phase 2a 逐字节一致
```

#### 边界（刻意**不**锁的东西）

裁定 5 管的是"**世界状态依赖什么**"，不是"整个项目不许提 PID"。三处例外各有正当理由：

| 位置 | 为什么允许 | 为什么不算违规 |
|---|---|---|
| `measured.py::MeasuredInputSampler` | 它就是那条外生输入通道本身 | 读数录进快照、可回放 |
| `governor.py` | VM 级组件，职责就是观测真实机器 | **不驱动世界**：`tick()` 不碰它；`pressure.mode='governor'` 在 `SoftEnvironment.start()` 里**响亮拒绝** |
| `simulation/launcher.py` | Environment Manager（2c）管的是**真实 OS 进程** | 属宿主层，停止前要核对"是不是我启动的那个" |

#### 新增测试：`soft_environment/tests/test_ruling5.py`（22 项）

```
① Food 是轻量逻辑资源
   test_food_is_a_lightweight_logical_resource          字段集合精确匹配 + 无身份字段
   test_food_ids_come_from_the_state_counter_not_the_os  id 形状 food_\d{6}
   test_food_ids_are_reproducible_across_runs           同 seed 两次运行 id 集合相同
   test_id_counters_live_in_the_snapshot_so_restore_... 计数器进快照、恢复后继续
   test_food_expiry_removes_the_object_instead_of_parking_it  跑 1000 tick 无死对象残留

② 世界对象不含真实身份
   test_sandbox_process_is_a_synthetic_world_object     字段集合精确匹配
   test_sandbox_process_ids_are_counters_not_pids       id 形状 proc_\d{6}
   test_process_cost_is_declared_not_measured           同 seed 成本完全相同（真读数做不到）

③ 真实读数只有一个入口
   test_measured_input_carries_only_aggregates          字段集合 + 换 sampled_at 不改指纹
   test_none_mode_means_the_world_eats_no_real_data     st.measured is None 且不进 to_dict
   test_only_the_measured_channel_writes_measured_state **源码级**：写入点恰好 1 处
   test_the_governor_is_not_wired_into_the_world_loop   tick() 源码不含 governor/psutil
   test_governor_mode_is_loudly_refused_not_...         NotImplementedError

④ 源码级依赖扫描
   test_core_modules_have_no_real_machine_dependency    7 个核心模块 × 9 种禁忌串（参数化）
   test_only_the_sampler_and_the_governor_touch_the_real_machine
   test_measured_module_imports_psutil_lazily           顶层不许 import psutil
```

> **测试自己的坑**：`food_ttl_range = (300, 900)`，第一版只跑 200 tick
> → 回收计数还是 0 → 假绿。跑够上界（1000）才成立。
> 另一处：源码扫描最初用 `"psutil" in src`，被 `__init__.py` 的 **docstring**
> （"Governor 会拉起 psutil"）误判成违规 → 判据改成 `import psutil` / `psutil.`。
> **扫描类测试要区分"提到"和"调用"。**

#### 验收

```
测试 772 → 794（新增 22 项），全量 EXIT=0
population=0 锚点 1e235c28a81a9bcc 未动
life/ freeze verify CLEAN
```

---

### 21.18 裁定 B 落地：`posture` 是**状态转移**，不是工具（2026-09-22）

#### 用户定案

```
Action 决定"做什么"，posture 决定"以什么内部状态做"。
posture 是状态转移，不是工具。
```

四个候选（A 由行为推导 / B 决策携带 / C 恒 balanced / D 并进 rest）中，
用户选 **B**：动作仍是那 4 个，`Decision.arguments` 旁边多一个可选 `posture` 字段，
缺省 = 不变。理由：**只有 B 保住了 §3 那个"先学何时切换策略，再学策略内干什么"
的分层分解意图** —— Brain 可以主动选姿态。

#### 改动清单（全部是纯加法）

| 文件 | 改动 |
|---|---|
| `ldm/core/schemas/decision.py` | `Decision` 加 `posture: Optional[str] = None`。**不在这里写枚举** —— `life` 是唯一权威 |
| `bridge/actions.py` | 新增 `commit_posture(rec, posture, *, executed)` —— 姿态提交的**唯一收口点**（与 `check_and_apply_death` 同构） |
| `bridge/loop.py` | `state_vector`/`state_delta` 带上 posture；决策携带 → 执行成功后提交；`trace_fields` 投影加 `posture_rejected` |
| `bridge/__init__.py` | 导出 `commit_posture` |
| `simulation/tests/_rig.py` | 新增 `posture_policy()` 夹具 |
| `simulation/tests/test_posture_transition.py` | 新增 **23 项** |

**工具集合一个都没多**：`ORGANISM_TOOLS` / `ACTION_TO_LIFE_BEHAVIOR` 仍是那 4 个；
`posture` 不在 `TOOL_SPECS` 里，`Validator` 也不管它（`Validator` 只管 action / target）。

#### 两条硬规则（实测精确成立）

```
① 只有 Action 执行成功后，才提交姿态转移
② 姿态值必须来自 life.config.POSTURES —— 非法值不提交，但**不静默**
```

| 场景 | `executed_action` | `posture_rejected` | `posture_from → posture_to` |
|---|---|---|---|
| 动作成功 | `organism.search` | `None` | `balanced → aggressive` |
| 动作失败（`INVALID_TARGET`） | `None` | `None` | `balanced → balanced` |
| 值非法（`"flying"`） | `organism.search` | `"flying"` | `balanced → balanced` |

后两种"没提交"**在台账里可区分** —— 否则 `posture_rejected` 就白加了。

规则 ① 的存在理由：否则会出现"行为失败了，但内部状态已经偷偷变了"，
对 restore / replay / 学习数据都很脏 —— 台账会显示一次**从未发生过的状态转移**。

#### 时序语义（是定义，不是实现细节）

```
以当前姿态行动，同时决定下一 tick 的姿态
```

`life.Organism.step()` 在函数**开头**就读 `POSTURE_MOD[st.posture]`，
所以本 tick 的行为效果用的是**旧姿态**。要"立刻生效"就得在动作之前改姿态，
那样 `before/after` 就无法解释这一 tick 的行为为什么是这个效果。

用**精确等式**钉死（不是"变了就行"）：

```
activity = spec.activity × POSTURE_MOD[posture][0]
```

`adapt` 实测 `activity` = `0.5000`（tick 1, balanced）→ `0.2250`（tick 2, latent），
比值恰好 `0.45`。若实现改成"先提交再行动"，tick 1 就会用 latent → 测试立刻炸。

#### ★ 下游通道现状：姿态**接对了**，但它的后果有几条是死的

`POSTURE_MOD[p] = (act_mult, gain_mult, risk_mult)`，四路调制。实测（不是推测）：

| 通道 | 受 posture 影响 | 证据 |
|---|---|---|
| `activity` | ✅ **活** | 台账 `effect.activity` 精确等于 `spec.activity × act_mult` |
| `stress`（= `life` 的 `risk`） | ✅ **活** | 负 risk 走 `risk_mult`：latent ×1.80 衰减最快；正 risk 走 `act_mult×gain_mult`。实测峰值 latent `0.0` / aggressive `0.0213` |
| `suspicion` | ⚠️ 只改**衰减速率** | 实测 3000 tick：峰值停在初值 `0.1142`，末值 `0.0` |
| `energy` 的 gain 通道 | ❌ **被 C5 绕过** | 见下 |
| `health` | ❌ 无 | `spec.health` 不乘姿态 |
| `fitness`（`w_risk × mean_risk`） | ❌ **未接线** | `compute_fitness` 只被 `life/env.py` 调用 |

**❌ 之一：`gain_mult` 结构性失效。** 用两面夹证钉住：

```
第一面（life 侧，gain_mult 活着）：
    latent     consume energy_delta = +1.2436
    balanced                        = +2.3260
    aggressive                      = +4.4908

第二面（bridge 侧，被 C5 绕过）：
    三档都是 +12.6050，且 food_energy = 12.785
    → 12.785 - 0.18(metabolism) = 12.605   ← 精确坐实 C5 口径
```

原因：`bridge/actions.py:413-421` 对 `organism.eat` **刻意覆盖**能量，
按计划 §3 C5 用 `food.energy`，绕过 `life` 的 `resource_gain × host.resource`。
`consume` 是唯一带 `resource_gain`（3.30）且启用的行为 → 于是 `gain_mult` 无路可走。

只做第二面是不够的 —— 那只能说明"结果相同"，说明不了"是 C5 干的"。

**❌ 之二：`fitness` 未接进主循环。** `fitness` 会吃 `mean_risk`（即 `stress`），
所以姿态**本应**影响适应度；但 `compute_fitness` 只被 `life/env.py`（Phase 13
独立环境）调用，`bridge/` 与 `simulation/` 里没有任何地方用它。

**⚠️ `suspicion` 是"单向归零"通道。** 实测 `monitor ∈ [0.1185, 0.292]`、
`evasion ≈ 0.101`：

```
增长项 = monitor×(1-evasion) × (activity+risk) × detect_k(0.020)
衰减项 = (1 - monitor×(1-evasion)) × detect_decay(0.010)

monitor=0.1185 → effective=0.1065 → 要 (activity+risk) > 4.20 才净增
monitor=0.2920 → effective=0.2623 → 要 (activity+risk) > 1.41 才净增
```

而 `activity + risk` 的实测上界约 `1.53`（`consume` 在 aggressive 下 `0.90 × 1.70`）。
用**最有利于检出**的策略（每 tick 都 `eat` + `aggressive`）跑 3000 tick，
`suspicion` 峰值仍停在初值、末值 `0.0`，`flagged` 始终 `False`。

#### ⚠️ 留给 Phase 4 的决策点

**这是"测试全绿但下一阶段无信号"的形态。** 23 项测试全过，姿态的接线、时序、
两条硬规则、可复现性都正确；但它的**生存后果**当前只剩 `stress` 一条，
而 `stress` 唯一的下游（`suspicion`）又是单向归零。

> **如果 Phase 4 的 LDM 要学"何时切换姿态"，当前世界几乎给不出可学的梯度。**

三条通道各自被一个**此前的决定**挡着，都不是接线 bug：

```
gain_mult  ← 计划 §3 C5 的 `EAT: food.energy`（刻意口径）
fitness    ← life/env.py 未接进主循环（Phase 5+ 演化的事）
suspicion  ← detect_k / detect_decay 的参数配比（life/ 冻结）
```

**每一条的修法都超出"接线"范围**（分别动 C5 口径、动 Phase 5 演化、动冻结的 `life/`），
所以本次**不动**，只把现状钉住：`test_posture_transition.py` 末尾四条测试会在
任一条被接活时立刻炸，逼改动者显式确认"学习信号变了"。

#### 验收

```
测试 794 → 817（新增 23 项）
    junitxml 权威判据：tests=817 failures=0 errors=0 skipped=0
    ⚠️ 本环境 **exit code 不可信** —— 沙箱 `[safe-delete]` 守卫会拦截 pytest
       收尾时对 `%TEMP%\pytest-of-<user>\garbage-*` 的批量删除（实测 3802 / 5534
       文件 > 阈值 50），进程以 `1` 退出**即使全部通过**。判成败必须用 `--junitxml`。
population=0 锚点  1e235c28a81a9bcc  未动
规则策略（不发 posture）指纹 73f82ded36b56dab  与 3.6 登记值一致（零回归）
三档姿态 activity 均值  0.2304 / 0.5000 / 0.8431
三档姿态指纹互不相同   → 机制是活的，不是休眠字段
posture 进快照 → restore 后 trace sha256 / fingerprint 逐位一致
life/ freeze verify CLEAN（12 文件 sha256 全匹配）
```

> **一处口径纠正**：我第一版写"姿态改变行为"，隐含"生存结果会不同"。
> 实测**不是** —— 同动作序列下 `energy`/`health` 完全相同，只有 `stress` 不同。
> 准确说法是：**姿态不改"做什么"，只改"以什么状态做"**，
> 而"什么状态"当前只有 `stress` 这一条进了世界。

---

### 21.19 Phase 4 Step 1：Brain 接入侦察（只读，2026-09-22）

按本项目一贯做法，进 Phase 4 前先**读真实接口、不猜**，产出一份可审的接入图与阻塞项。
**本次未改任何实现**（只加了一条跨层一致性测试，见下）。

#### 接口关系图（全部实际读取）

```
bridge/loop.py
    Policy = Callable[[dict], dict]                    ← 策略协议：收 context，回原始 dict
    OrganismRuntime.policy: Policy = survive_policy
    _step_organism():
        raw = dict(self.policy(context))
        tool_id/target_id = raw["tool_id"], raw["target_id"]
        decision = Decision(..., arguments=act.instantiate_arguments(tool_id, target_id, state))
                  ↑ ⚠️ **policy 给的 arguments 被丢弃**，bridge 自己重建

bridge/sensor.py
    to_decision_context(obs, entities, tools, goal, history) -> dict
        ⚠️ docstring 明写：**刻意产出 LDM 的数据集格式**
           (`state.entities` 是 list；`_is_dataset_context` 用它区分格式；
            训练数据就是长这样)
    history_entry(step, decision, observation) -> {step, action:{...}, observation:{...}}
        ⚠️ 形状**由 `ldm/model/encoding.py::_hist_positions` 的读键决定**

ldm/core/protocols/model_interface.py
    DecisionModel.decide(context) -> Decision            ← 模型协议：回 **Decision 对象**
    DecisionModel.train_batch(contexts, actions) -> float

ldm/model/decision_model.py
    ModelConfig.tool_ids = DATASET_TOOL_IDS  (9 个 filesystem/process/network 工具)
    ModelConfig.PRESETS = tiny(6×256×FFN10 ≈10M) / small(≈25M) / medium(≈50M)
    TorchDecisionModel.decide(context) -> Decision
    TorchDecisionModel.decode_batch(contexts, bias=None) -> [dict]
    TorchDecisionModel.train_prepared(prepared) / evaluate_loss / train_batch
    TorchDecisionModel.state_dict() / load_state_dict()
    _context_tools(context) = [t for t in context["tools"] if t in cfg.tool_ids]
                              or [t for t in cfg.tool_ids if t != "finish"]
                              ↑ **更正**：回退的是 `cfg.tool_ids`（那 9 个），不是"数据集全表"
    max_actions = 16                      ← **动作头固定 16 槽，与 len(tool_ids) 无关**
    TARGET_TYPE_BY_TOOL   ← 解码掩码（Phase 3.4 已加 organism 条目）

    RuleBasedModel.decide(context) -> Decision    ← 目标分派式，只认 6 个 goal：
        READ_CONFIG / READ_FILE / FIND_FILE / LIST_DIRECTORY /
        IDENTIFY_PORT_OWNER / INSPECT_PROCESS / PORT_OWNER_DETAILS
        其余一律 `self._finish("unknown_goal")`
        ⇒ organism 的 goal 不在其中 ⇒ 它**不能**当生物的规则脑

ldm/evaluation/rollout.py
    rollout_episode(policy, ...) 里就是 `policy.decide(context)` → 与上面 Policy 同形
```

**结论：接入面比预想小。** 两边协议只差一层薄适配（`Decision` → 原始 dict），
而 `to_decision_context` / `history_entry` **本来就是按 LDM 数据集格式写的**。

#### ★ 阻塞 1：`tool_ids` 里**零个** organism 工具（硬阻塞）

```
ModelConfig().tool_ids
  = ('filesystem.list','filesystem.stat','filesystem.read','process.list',
     'process.inspect','network.sockets','network.interfaces','runtime.list','service.list')
organism 工具在其中的个数 = 0
```

实测复刻 `_context_tools` 的逻辑（bridge 传的是那 4 个 organism 工具）：

```
context["tools"] = [organism.search, organism.move, organism.eat, organism.rest]
  → 与 cfg.tool_ids 无交集 → 过滤后为空
  → 走回退分支 `[t for t in self.cfg.tool_ids if t != "finish"]`（decision_model.py:426-427）
  → **回退到那 9 个 fs/net 工具**，模型只能在这 9 个里 argmax
```

再实测这个后果链的最后一环（真实 binding）：

```
apply_action(binding, "filesystem.read")   -> ToolError: not an enabled organism action
apply_action(binding, "process.inspect")   -> ToolError: not an enabled organism action
apply_action(binding, "network.sockets")   -> ToolError: not an enabled organism action
对照 apply_action(binding, "organism.search") -> life_behavior = "adapt"   ✅
```

```
=> 直接换 policy 的后果：
   模型每次都输出非 organism 工具 → ToolError → effect=None
   → apply_fallback → idle → 生物永远 idle → STARVATION
```

**所以"policy 换成 LDM，其余管线不动"这句话在当前代码下不成立。**

#### ★ 阻塞 2：训练数据里**零个** organism 样本

```
data_v2/train.jsonl  65,031 条样本，工具分布：
    None(16000) / filesystem.list(14707) / process.inspect(12750) /
    filesystem.stat(5783) / filesystem.read(4885) / process.list(4381) /
    network.sockets(3439) / service.list(2143) / runtime.list(943)
organism.* = 0 条
```

`tool_ids` 是 action head 的**输出索引语义**，换表等于让已训好的 head 失去意义
→ **必须重训**，而当前没有任何 organism 决策数据。

#### ★ 阻塞 3（**已更正**）：有 ckpt 能挂载，但**动作头语义对不上**

初稿写的是"没有可挂载的已训 checkpoint" —— **复核后不成立**，此处更正。
`torch.load` 三个都成功，且都带 `config` + `modules`：

```
runs/exp_large_001/checkpoints/best.pt   41,661,615 B
runs/exp_v2_001/checkpoints/best.pt      41,661,615 B
runs/exp_v2_hn_001/checkpoints/best.pt   41,661,615 B
（另有 *_attempt1 / *_attempt2；runs/_pt_* 与 .ptmp_* 下才是测试临时文件）

config: hidden_size=256 / layers=6 / num_heads=4 / ffn_multiplier=10
        max_actions=16 / max_entities=64 / hash_buckets=4096 / dropout=0.1
        tool_ids = 那 9 个 fs/net 工具（organism = 0）
参数量 = 10,408,859
```

**结论修正**：ckpt 存在且可加载，**但 `tool_ids` 里零个 organism 工具** →
挂上去仍然只能输出 fs/net 工具 → 与阻塞 1 汇成同一条死路（ToolError → idle → 饿死）。
所以"缺 ckpt"是**表述错误**，真实缺口是"**缺一个动作头语义对得上 organism 的 ckpt**"。

仍然成立的部分：`runs/exp_life_imitation.py`（Phase 13c 的 BC/CEM 对比实验）确实是
**独立研究脚本** —— 19 维观测 + 小 MLP，只写 JSON 报告（`Path(args.out).write_text(...)`），
**不保存策略产物**。

#### ★ 更正（续）：动作头是**固定 16 槽**，与 `tool_ids` 无关（回应阻塞 2）

初稿说"`tool_ids` 是 action head 的输出索引语义 → 换表**必须重训**"。方向对，但**成本被高估了**。

实测：

```
ModelConfig.max_actions = 16                            # 不是 len(tool_ids)
ckpt 里 action_head.proj.weight = (16, 256) / bias = (16,)
_forward_features: action_logits = action_head(pooled, max_actions - 1)   # 全宽 16
_context_tools 决定的是"第 j 个槽对应哪个 tool_id"，**不是槽的个数**
decode_batch: action_idx == 0 → finish；1..n → tools[action_idx - 1]
```

**推论**：换到 organism 工具表 **不需要改任何模型结构**
（4 个 organism 工具 + finish = 5 槽 ≪ 16）。被"训死"的只是**槽位索引 ↔ 工具名**的对应关系。
因此至少三条路，成本依次下降：

```
路线 A（最贵）全量重训：造 organism 数据 → 从头训
路线 B（中）  冻结 entity_encoder + backbone，**只重训 action_head / target_head**
              —— 这才是"换表"的最小充分改动；与 Phase 13c"2k~36k 够用"同向
路线 C（最便宜）只改 tool_ids 不重训：**不可行** —— 已训的 16 槽语义是 fs/net，
              强行重映射等于喂噪声（会静默退化成随机选工具 → 大概率 idle → 饿死）
```

#### ★★ 实测（只读探针，2026-09-22）：编码器泛化 + 动作头语义

上面那句"编码器能否泛化没有证据"**已经不再是假设 —— 测掉了，结论不利。**

探针：用真实 `OrganismRig` 跑 60 tick，**录制策略收到的真实 context**（60 个），
再把 `runs/exp_v2_001/checkpoints/best.pt` 挂上 `TorchDecisionModel` 实测。

**① 真实 organism context 长什么样（首次实测）**

```
context keys   = ['history', 'state', 'task', 'tools']
context['tools']  = ['organism.search','organism.move','organism.eat','organism.rest']
context['task']   = {'goal': 'SURVIVE', 'parameters': {}}
state keys     = ['entities', 'observation', 'relations']
entities 数     = 12；entity types = ['food','location','sandbox_process']
（**没有 organism 类型的实体** —— 与"visible_entities() 不含自己"一致）
```

**② ⚠️ 新发现的静默陷阱：`load_state_dict()` 会用 ckpt 里的 config 覆盖 `self.cfg`**

```
ldm/model/decision_model.py:718
    self.cfg = replace(self.cfg, **{k:v for k,v in state["config"].items()
                                    if k in self.cfg.__dataclass_fields__})
```

实测：构造时传 `tool_ids = 4 个 organism 工具` → `load_state_dict(ckpt)` 之后
`_context_tools(ctx)` **又变回那 9 个 fs/net 工具**。也就是说
**"改配置"这一步会被加载动作静默撤销**，包括 `tool_ids` 与 `max_actions`。

- 只在**加载后**再 `model.cfg = replace(model.cfg, tool_ids=ORGANISM_TOOLS)` 才生效（实测 ✅）。
- 这是一个**没有任何提示**的陷阱：先写 `ModelConfig(tool_ids=...)` 再 `load_state_dict`
  是**最自然的写法**，而它是错的。**Phase 4 第一件事就该给它加绊线测试。**

**③ 动作头在 organism 上下文上的实际输出（tool_ids 已强制覆盖后）**

```
60 个真实 organism context 的解码分布 = {'organism.rest': 1, 'None': 59}
                                            ↑ None = action_type "finish"
action logits 极差 (max-min) 均值 = 18.94      ← **不是没意见，是很有意见**
```

**对照**：同一个 ckpt 在 `data_v2/train.jsonl` 的真实数据集 context 上分布正常：
`process.inspect(70) / filesystem.list(50) / None(24) / filesystem.stat(22) /
process.list(13) / network.sockets(7) / filesystem.read(7) / runtime.list(5) / service.list(2)`

⇒ **失败模式不是"随机选工具"，而是"自信地选 `finish`"。**
（我上一稿写的"会静默退化成随机选工具"**也是错的**，此处一并更正。）

**④ 决定性证据：冻结 encoder 的 pooled 特征在 organism 上下文上近乎常数**

```
                     两两余弦相似度
organism context (60)   min= 0.3315   mean= 0.9732   max=1.0000
dataset  context (60)   min=-0.5571   mean= 0.2296   max=1.0000
                       ↑ 同量级对照：in-domain 特征分得很开
pooled 形状 = (60, 256)；L2 范数 均值 16.72 / 标准差 0.109；跨上下文每维 std 均值 0.1476
```

**60 个差异很大的生物状态被压到几乎同一点**（余弦 0.97 vs 域内 0.23）。
这不是"完全退化成一个点"（min 0.33 说明仍有少量可分性），但**分辨率只剩约四分之一**。

#### ★ 三条路线的实测裁决（取代上一稿的推测）

| 路线 | 上一稿判断 | **实测裁决** |
|---|---|---|
| A 全量重训 | 最贵 | **可行**（唯一无未验证前提的路） |
| B 冻结 encoder+backbone，只换 action/target head | "最省，但依赖未验证假设" | ⚠️ **证据不利**：encoder 把 organism context 压到余弦 0.97，线性头能分出的东西受限于此。**不是绝对不可行，但必须先做"解冻部分层 / 从头训 encoder"的准备** |
| C 只改 `tool_ids` 不重训 | "不可行（会退化成随机）" | ❌ **实测否决**，且失败模式是**自信地选 `finish`**；再叠加 ② 的覆盖陷阱，写对了也不会生效 |

**→ 建议：Phase 4 走 A（或 §21.19 待裁定 ② 的 (b) 小 MLP 路线），不要指望"只换一个头"。**
若要试 B，**前置实验**必须是"冻结 encoder + 线性探针"能否在 organism 数据上把动作分开，
而不是直接上 BC。

**探针脚本**：`D:/tmp/probe_p4.py`（只读，不写任何项目文件）。


#### 隐患：两张同名 `TARGET_TYPE_BY_TOOL`（已补测试）

```
ldm/model/decision_model.py:42   ← 解码掩码：模型**能给**什么 target
bridge/actions.py:160            ← 校验白名单：世界**接受**什么 target
```

两边**没有 import 关系**（`ldm` 不许反向依赖 `bridge`），靠人肉保持一致 —— 而
"无 target"的写法是**相反**的：

```
LDM 侧：**省略键**    → .get(tool) is None → allowed=[] → 不给 target
bridge 侧：**显式 ()** → spec.target_types == [] → Validator 不查类型
```

实测两侧当前在 `organism.move` / `organism.eat` 上一致（无漂移），但**无测试锁**。
已补 `test_the_two_target_type_tables_agree_on_every_organism_tool`，
并实测三种漂移（LDM 侧漏一条 / bridge 侧漏一条 / 只改一边加类型）**全都会炸**。

漂移后果（两种都**静默**）：

```
LDM 侧漏  → 模型永远不给该工具选 target → target_id=None
            → move/eat 直接 ToolError → 回退 idle → **能力凭空消失**
bridge 侧漏 → Validator 不查类型 → 非法类型目标穿过校验，在 handler 里才 success=False
            → 把 3.4「缺口 1」的修复悄悄退回两层
```

#### 另一处口径不一致（未改，仅记录）

`_step_organism()` 用 `act.instantiate_arguments(tool_id, target_id, state)` **重建**参数，
**丢弃 policy 返回的 `arguments`**；而 `TorchDecisionModel` 自己也有
`_instantiate_arguments`（"结构化解码"）。两条独立实现必须给出同一结果，但无测试锁。
当前对 organism 工具是平凡映射（`{"target": <entity_id>}`），风险低；**Brain 接入后**需复核。

#### 结论：Phase 4 的真实工作量

```
✅ 已有：策略协议同形（薄适配即可）
✅ 已有：context / history **本就是** LDM 数据集格式
✅ 已有：decide / decode_batch / train_prepared / state_dict 全套
✅ 已有：eval() 纪律修好（否则两次评估指标不同）
✅ 已有：organism 的 target 类型掩码（Phase 3.4）
✅ 已有：**三个可加载 ckpt**（各 10.4M 参数）—— 但动作头是 fs/net（见阻塞 3）
⚠️ 实测：这三个 ckpt 的 encoder **对 organism context 几乎不区分**（余弦均值 0.9732 vs 域内 0.2296）

❌ 缺 1：organism 工具进 `tool_ids` 的 ModelConfig（**不改模型结构**；且必须在 `load_state_dict` **之后**设，否则被覆盖）
❌ 缺 2：organism 决策数据（生成 + 标注）
❌ 缺 3：一个**动作头语义对得上 organism** 的 ckpt（路线 A 全量重训 / 路线 B 只换头）
❌ 缺 4：`Decision` → `Policy` 原始 dict 的薄适配
```

**Phase 4 ≠ 换一行 policy。** 后两项是研究工作量（造数据 + 训练），不是接线。
参照 Phase 13c 的实测结论（§21.x / `exp_life_imitation.py`）：
默认 Brain 规模应在 **2k ~ 36k 参数**，10M 降为可选探针 —— 而现存的三个 ckpt 全是 10.4M。

#### ★ 更正记录：侦察结论本身也要复核（教训）

本次对初稿做了**三处实测更正**，全部是"不复核就会带着错误前提开工"的类型：

| 初稿 | 实测 | 影响 |
|---|---|---|
| `_context_tools` 回退到"**dataset 全表**" | 回退到 **`cfg.tool_ids`**（`[t for t in cfg.tool_ids if t != "finish"]`） | 描述性，但会误导后续找错地方 |
| "**没有**可挂载的 ckpt" | **有三个**可加载的 10.4M ckpt，只是动作头是 fs/net | 影响成本判断：从"零资产"变成"有半个资产" |
| 换表**必须重训**（隐含"要动架构"） | 动作头是**固定 16 槽**，架构不用动；只需重训/换头 | **最大的一处**：把 Phase 4 从"重训一个模型"降到"可能只换一个头" |

| 换表后"会静默退化成**随机**选工具" | 实测是**自信地选 `finish`**（59/60，logits 极差 18.94） | 失败模式不同 → 排查方向也不同 |
| （初稿未意识到）"构造 `ModelConfig(tool_ids=…)` 即可换表" | `load_state_dict()` **静默用 ckpt config 覆盖 `self.cfg`** → 换表被撤销 | **新陷阱**：最自然的写法就是错的，且无任何提示 |

**教训（写进流程）**：侦察阶段写下的"没有 X / 必须 Y"这类**否定式与必然式结论**，
必须逐条给出**实测命令与输出**；否则它就是猜测，会在下一阶段变成错误前提。
本轮的 `runs/exp_v2_001/checkpoints/best.pt` 一读即翻案，说明"没找到" ≠ "不存在"。
**推论**：对"接入前必读"类的侦察，**"能跑的都跑一遍"比"读代码推断"便宜得多** ——
本轮四个结论里有两个（覆盖陷阱、`finish` 失败模式）是**只有跑起来才会发现**的。

#### 待裁定

```
① Phase 4 先学**动作选择**（能量/生存有清晰梯度），posture 暂不学习？
   还是先接活某条姿态下游通道（见 §21.18）再进 Phase 4？
② Brain 用哪条路线：
   (a) 复用 `ldm` 的 `TorchDecisionModel` + **全量重训**（保持"LDM = 大脑"）★ 实测唯一无前提
   (b) 复用 `exp_life_imitation.py` 的小 MLP 路线（19 维观测，2k~36k 参数，
       与 Phase 13c 结论一致，但**不走 `ldm/`** —— 与世界观"LDM = 大脑"有张力）
   (c) 复用已有 10.4M ckpt 的 `entity_encoder` + `backbone`，只重训 action/target head
       —— ⚠️ **已实测，证据不利**（encoder 把 organism context 压到余弦均值 0.9732，
          域内是 0.2296）→ 不建议作为 Phase 4 主路线
③ organism 决策数据从哪来：规则策略 rollout？还是先跑一轮演化/启发式收集？
④ 【本轮新增】是否先把两个 `ldm` 侧陷阱加绊线测试（**不改实现**，纯加法）：
   (i) `load_state_dict()` 会静默用 ckpt config 覆盖 `self.cfg`（含 `tool_ids` / `max_actions`）
   (ii) `RuleBasedModel.decide()` 对未知 goal 一律 `finish("unknown_goal")`
```

#### 本次改动

```
新增 1 项测试：bridge/tests/test_actions.py::test_the_two_target_type_tables_agree_on_every_organism_tool
测试 817 → 818（junitxml: failures=0 errors=0 skipped=0）
未改任何实现代码
```

---

## §21.20 Phase 4-A 落地与验收（✅ 已完成，2026-09-22）

> **Phase 4-A 的定位（用户 2026-09-22 收紧）：让 Brain 第一次真正进入 Digital Organism
> 的生命闭环。** 规则教师 rollout 只是 **Bootstrap 手段，不是最终智能来源**；
> "Brain 学会了教师行为" 是 **bootstrap experiment 的结果，不是项目目标**。
> 原始主线始终是：
>
> ```
> Digital Organism → 真实环境 → 感知 → Brain → 决策 → 行动
>   → 内部状态变化 → Life → 历史/反馈 → 学习/适应/进化 ↺
> ```
>
> 四项裁定（Action 作为第一个监督目标 / 路线 A 全量重训 / 规则教师 rollout 造数 /
> 两个陷阱加 tripwire）全部执行完毕。结论：**Brain 已能仅凭 organism context 进入真实
> `Validator → Executor → life` 闭环并稳定运行**（7/8 held-out seed 跑满 1000 tick）。

### ★★ 贯穿后续所有裁定的约束条款（用户 2026-09-22 定）

> **任何阶段性实验都可以暂时简化学习目标，但不能为了实验方便而改变 Digital Organism
> 原本的能力边界。**

| 能力边界 | 状态 |
|---|---|
| 4 个 organism 工具（`search` / `move` / `eat` / `rest`） | **保持 ✅** |
| `posture` 作为内部状态参与生物状态 | **保持 ✅** |
| `Life` | **保持 ✅** |
| `history` | **保持 ✅** |
| `evolution` | **后续 ✅**（不是取消） |
| `Brain` 已接入 | **✅** |

**当前只选了"Brain 的第一个可训练目标 = Action"** —— 因为 posture / fitness / gain
通道尚未形成足够干净的学习信号。**这不等于"以后只需要学 Action"，也不等于
"Action 空间不需要 move"。**

### Phase 4 后续路线（**不是**"BC accuracy 1.0 → 项目完成"）

```
Teacher coverage → move → target selection → 更丰富的行为反馈
  → posture learning → history-conditioned decision → self-improvement / evolution
```

### 交付物

| 文件 | 角色 | 规模 |
|---|---|---|
| `simulation/organism_dataset.py` | 裁定 3：确定性规则教师 rollout → `data/organism/` | 7,282 / 2,000 行，71 MB |
| `runs/train_organism_brain.py` | 裁定 2：`BCTrainer` 全量重训（preset `xs`/`s`/`m`） | `xs` = 38,339 参数 |
| `runs/eval_organism_brain.py` | 验收：静态 + 闭环 + `--ablation` | — |
| `bridge/brain.py` | **唯一适配层**：`DecisionModel` → `Policy` | — |
| `ldm/tests/test_phase4_tripwires.py` | 裁定 4：锁两个陷阱（纯测试） | 14 条 |
| `ldm/tests/test_observation_encoding.py` | 锁 `self` 进输入 + 不是 target 候选 + 旧数据零影响 | 23 条 |
| `bridge/tests/test_brain.py` | 锁适配器契约 + 三条静默饿死路径 + ckpt 构造口径 | 18 条 |

**源码改动只有 3 处，全部纯加法**（见下节）。`life/` **未动**（`freeze.py verify` → `[CLEAN]`）。

### ★★ 决定性发现 1：BC 学不到，因为输入里没有那个变量

**症状**：`xs` 首次训练 `train_loss` 1.97→0.87，`valid_loss` 2.28→4.95，
`action_accuracy` **全程钉在 0.622 —— 正好是多数类基线**（只学会输出常量 `search`）。

**根因（实测）**：`build_sample_features` 只编码 `task` / `history` / `state.entities`，
**从不编码 `state.observation.self`**。逐字段变异探针：

```
hunger 0.10 -> 0.95          token 序列与基线相同 = True
health 100  -> 40            token 序列与基线相同 = True
energy 60   -> 5             token 序列与基线相同 = True
stress 0.0  -> 0.9           token 序列与基线相同 = True
location zone_01 -> zone_03  token 序列与基线相同 = True
--- 对照 ---
改 entities[0].attributes.energy -> 序列变化 = True
```

而规则教师 `survive_policy` 的决策树**只依赖自身状态**
（`hunger` / `health` / `stress` / `location` + 视野实体列表）。
→ **BC 在数学上不可能学会教师策略**；这不是调参问题，是输入缺变量。

**修法**：`encoding.py` 新增 `_observation_position()`，在 `[task]` 后插入 binned 的 `self` 位置。
布局变成 `[task] + [self?] + [hist × k] + [entity × n]`；`entity_positions` 由**运行时长度**
推出 → **不需要手工位移**；`n_th = len(positions) - len(entity_positions)` 自动把 `self`
算作**上下文位置** → TargetHead 不会去"吃自己"。

**旧数据集零影响（实测）**：`data_v2` 的 `state` 只有 `{entities, relations}`，
`observation` 是**同级兄弟键** → `state.observation` 在旧数据里**永不出现** → 补丁严格 no-op。
`data/organism` 的 sha256 与 `dataset_meta.json` **完全一致**，证明编码改动没碰数据。

**连续量必须先粗网格量化**（`embeddings.py::discretize_value` + `attribute_tokens(discretize=True)`，
**默认 False**）：`value_tokens(float)` 取 `str(v)` → `0.68` 与 `0.69` 落**不同哈希桶**。
对实体标识值（pid/端口/路径）这是想要的；对**观测量**是灾难。A/B 实测：

| 编码方式 | valid acc | 多数类基线 | `search` 召回 | `rest` 召回 | `eat` 召回 |
|---|---|---|---|---|---|
| 不打补丁（对照） | 0.578 | 0.578 | 1.000 | 0.000 | 0.000 |
| `raw`（float 原样） | 0.582 | 0.578 | 0.990 | 0.026 | 0.000 |
| **`binned`（粗网格）** | **0.999** | 0.578 | 0.9984 | **1.000** | **1.000** |
| `numeric_raw`（走 `num` 通道） | 0.6405 | 0.622 | 0.9855 | 0.0809 | 0.000 |
| `numeric_norm` | 0.625 | 0.622 | 0.9895 | 0.0279 | 0.000 |

→ **token 通道能解，`num` 数值通道解不了**（小模型下 `nn.Linear(8, d4)` 学不出阈值）。

**修后 `xs` 训练**：valid acc **1.0**；三类召回全 1.0；预测直方图与标签**逐个数字相等**
（`eat` 76/76、`rest` 680/680、`search` 1244/1244）；训练集 0.9984。
相变在 **epoch 3**（0.622 → 0.962）—— 正是"输入终于能看见自身状态"该有的跳变。

### ★★ 决定性发现 2：动作头基本学对，缺陷在 target 头

静态指标（valid 2000 条）里 `BCTrainer` 报的 `target_accuracy = 0.962` 是**假象** ——
它被 None 样本淹没（`(2000−76)/2000 = 0.962`）。单独算 `eat` 子集（n=76）：

```
动作对 = 1.0      目标也对 = 0.0395      （预测散在 15 个 food id 上）
```

**消融归因**（保留 Brain 的动作、只把 `organism.eat` 的目标换成教师规则 `max(foods, key=energy)`）：

| 策略 | 存活 seed | 存活 tick | **首次与教师分歧 tick** |
|---|---|---|---|
| 规则教师 | 8/8 | 8000/8000 | — |
| Brain（原样） | 7/8 | 7108/8000 | **中位数 6** |
| Brain + 教师目标 | 7/8 | 7634/8000 | **中位数 636**，5/8 seed 全程完全一致 |

→ **首次分歧从 tick 6 推到 636，且 5/8 seed 跑满 1000 tick 动作与教师逐条相同**。
结论：**动作头学对了；把差距拉开的元凶是 target 头**。
（容量解释：`hidden_size=32` 时实体 attr 通道只有 `dim/8 = 4` 维，要学 15 个能量桶的正确排序。）

### 验收（七项全过）

| 判据 | 结果 |
|---|---|
| ① Brain 真能驱动生物存活 | **7/8 seed、7108/8000 tick**（教师基线 8/8、8000/8000；唯一死亡 = seed 207 tick 108 `STARVATION`） |
| ② 动作分布不退化 | 3 种 life behavior（`adapt` / `consume` / `idle`），无单一动作塌缩 |
| ③ 无效动作率 | **0**（Validator 拒绝 0、`fallback` 0、Brain 非 organism 输出 0） |
| ④ `population=0` 指纹不变 | `1e235c28a81a9bcc132a7780a44f6429`（**与锚点一致**，逐位 MATCH） |
| ⑤ `life/` CLEAN | `[CLEAN]` 12 文件全 sha256 匹配 |
| ⑥ 确定性 | `cli verify` 逐位 MATCH（pop 0 / pop 1 各一次）；数据集 sha256 与 meta 一致 |
| ⑦ 全量测试 | **873 tests / failures=0 errors=0 skipped=0**（junitxml） |

### 顺带发现的两个结构性问题（**留待 Phase 4-B 裁定**）

**① 教师永不输出 `organism.move`（0 / 10000 次决策）。**
分支可达性实测：`hunger > 0.45` 命中 398 次、`hunger > 0.25` 命中 6840 次、
"存在别的 zone" 命中 10000 次；但

```
health < 55   命中 0 次（实测最低 86.62）
stress > 0.55 命中 0 次（实测峰值 0.1490，差 0.4010）
```

→ **`move` 分支与 `health<55` 的 rest 分支结构性不可达**，根因是**量纲不匹配**：
`life` 期望 `stress` 能到 0.55，启动期投影只给到 0.1461。

**后果（因果链已证）**：`data/organism` 的 seed 7 —— 本地食物在 tick ~200 耗尽
（`foods=0`），`stress ≈ 0` 使 `move` 永不触发，生物无法迁移，`search` 持续烧能量
→ **tick 281 饿死**（`STARVATION`，energy −1.085）。

**定性（用户 2026-09-22 明确）：这是「当前教师数据生成能力的缺陷」，
不是「数字生物的 Action 空间不需要 move」。**

- ✅ **4 个工具保持**（`search` / `move` / `eat` / `rest`）—— 能力边界不变；
- ❌ 不能读成"Phase 4 先接受三动作"—— 那会**直接改掉原始设计**；
- 修法是**先修教师的阈值覆盖**（让 `move` 分支可达），**而不是删掉 `move`**。
  `stress` 阈值 0.55 与启动期投影只给到 0.1461 是**量纲不匹配**，属教师侧问题，
  是 Phase 4-B 的第一件事。

**② `load_brain_policy` 必须用 ckpt 自带的 `config` 构造模型。**
用 `ModelConfig()` 默认值（hidden 256 / buckets 4096）去装 `xs` ckpt（32 / 512）→
`RuntimeError: size mismatch for emb_type.weight`。这是 `load_state_dict` 陷阱的
**第二种形态**（第一种是它覆盖 `self.cfg`）。已加回归测试。

### 三条静默饿死路径（适配器必须响亮失败）

`bridge/brain.py::BrainPolicy` 默认 `strict=True`，三条路径当场抛错：

1. 输出 organism 动作集**之外**的工具 → `apply_action` 抛 `ToolError` → 循环回退 `idle`；
2. 输出 `finish` → `_step_organism` 当"没走工具" → `apply_fallback` → `life.idle`
   （旧 ckpt 在 organism context 上实测 **59/60 输出 finish**，logit margin 18.94）；
3. 输出 `action_type="invalid"`。

想表达"这一 tick 不做动作"用 `organism.rest`（→ `life.idle`）。

### 复现命令

```bash
python -m simulation.organism_dataset --out data/organism          # 造数（11.6 s）
python runs/train_organism_brain.py --preset xs --epochs 12        # 训练（181 s）
python runs/eval_organism_brain.py --mode all --ablation           # 验收 + 消融
python -m simulation.cli verify --ticks 1000 --population 0        # 回归锚点
python runs/baselines/life-baseline-phase13/freeze.py verify       # life/ 漂移
```

### 本轮范围确认（全部遵守）

⚠️ **这不是"冻结 posture"。** posture 机制**保留并继续参与生物状态** ——
`Decision` 仍携带 `posture`、`commit_posture` 仍在动作成功后提交（裁定 B 不变）、
四路调制通道仍在代码里。**只是 Phase 4-A 暂不把 posture 作为主要监督学习目标**，
因为现有信号不干净：

```
activity     ✅ 活
stress       ✅ 活
suspicion    ⚠️ 单向归零
energy gain  ❌ 被 C5 的 EAT 口径绕过
fitness      ❌ 尚未接入主循环
```

正确说法：**「posture 机制保留并继续参与生物状态，但 Phase 4-A 暂不把 posture 作为
主要监督学习目标」** —— 这与"posture 不重要"完全是两回事。

❌ 未把 posture 作为监督目标（接口保留，`BrainPolicy.posture` 默认 `None`）
❌ 未修改 `life/`（`[CLEAN]`）
❌ 未接 fitness evolution（**后续阶段做，不是取消**）
❌ 未改 C5 `eat` 口径
❌ 未用旧 checkpoint 推理（`load_brain_policy` 只读 `runs/exp_organism_*`）
❌ 未把旧 65k 数据混进 organism dataset（`data/organism` 与 `data_v2` 完全隔离）
❌ 未做 evolutionary data generation（本阶段是纯规则教师 rollout = bootstrap）

---

## 附录 A：计划补充 17 条的落位表

| 补充条款 | 落位 |
|---|---|
| §1 Shared LDM Brain | §3 C2 / §5.1 / §10.2 |
| §2 8GB 不全部交给生物 | §4.1 |
| §3 环境监控 = 生态监控 + 资源保护 + 实验安全 | §10.1 |
| §4 三级压力 | §3 C4（五级策略阶梯，kill 降为倒数第二级） |
| §5 kill 是软环境机制 | §3 C4 硬边界 |
| §6 生物本身必须极小 | §8.1 |
| §7 计算也有代谢成本 | §3 C5 / §11.2 |
| §8 不要每 tick 调 Brain | §3 C3 / §10.2 |
| §9 Simulation Engine 改批量 | §10.2（`decode_batch` 已存在） |
| §10 初始种群很小 | §14 Phase 10 / §15.1 |
| §11 软环境限制规模 | §9.3 |
| §12 Resource Governor | §10.1（提前到 Phase 1） |
| §13 反馈回路 | §5.1 |
| §14 内存变成环境资源 | §3 C6 |
| §15 进食真正消耗环境资源 | §3 C5 |
| §16 第一版规模 | §15.1 |
| §17 开发顺序调整 | §14 |

**全部 17 条已落位，无遗漏。**

---

## 附录 B：本版实测数据来源

| 数据 | 来源 |
|---|---|
| tiny preset ≈ 10M 参数 / checkpoint 39.7 MB | `ldm/model/decision_model.py` `ModelConfig.PRESETS` + `du` |
| `decode_batch()` 已存在 | `ldm/model/decision_model.py:428` |
| `ldm/agent/scheduler.py` 是任务调度器 | 实读该文件 |
| `life/` 模块清单与 12 项单测 | `ls life/ life/tests/` |
| `life` 未被 pytest / setuptools 收集 | `pyproject.toml:33` 与 `packages.find` |
| 非退化验证 5 判据 + 2×2 归因 | `runs/phase13_life_layer_host_sim.md` |
| 表达力 vs 优化器（2k 饱和 / 45% 是优化器的锅） | `runs/phase13c_expressivity_vs_optimizer.md` |
| 磁盘占用 2.4 GB / checkpoint 476 MB | `du -sh` + `find -printf` |
| **Phase 0 实测：torch 运行时 177.2 MB / 权重 39.71 MB / 10 408 859 参数** | `runs/baselines/rss_baseline.md` |
| **Phase 0 实测：batch 64 提速 2.57×，内存只多 80.8 MB** | 同上 |
| **测试收集数 211 → 259** | `pytest --collect-only` 修前 / 修后 |
| **`life/` 12 文件 sha256 基线** | `runs/baselines/life-baseline-phase13/MANIFEST.sha256` |
| **Governor 观察模式 26 项单测** | `soft_environment/tests/test_governor.py` |
| **§19 审查：`pickle(LifeEnv)` = 5.8 KB，恢复后确定性一致** | 本次实测 |
| **§19 审查：`Validator` 通用性（只有 filesystem.read/list 硬编码）** | 读 `ldm/executor/validator.py` |
| **§19 审查：`Entity.type` 是自由字符串，不校验** | 读 `ldm/world/entity.py` |
| **Phase 2a 实测：trajectory 146 B/个体·tick，是快照的 277 倍** | `runs/baselines/snapshot_baseline.md` |
| **Phase 2a 实测：population 1→32 时 RSS Δ 恒为 +0.2 MB** | 同上 |
| **Phase 2a 实测：状态线性增长缺陷（39.9 KB → 377 KB）与修复后平台化（~450 KB）** | 同上 |
| **Phase 2a 验收：`verify` 指纹逐位一致** | `python -m simulation.cli verify --ticks 1000` |
| **Phase 2a 验收：6 个切分点全部逐位一致** | `python -m simulation.cli verify --ticks 1000 --splits 1,37,100,199,399,999` |
| **`EnvironmentEvent` 强制要求 WorldState payload（计划 §9.4 兼容性做不到）** | 读 `ldm/core/schemas/world_state.py` |
| **`ToolRegistry.register()` 需要 handler 参数** | 读 `ldm/tools/registry.py` |
| **`normalize_permissions()` 会静默丢弃不在 `ALL_PERMISSIONS` 里的标签** | 读 `ldm/tools/capability.py`（Phase 3.4 问题一） |
| **`ToolExecutor` 只传 `decision.arguments`，`target_id` 不进 handler** | 读 `ldm/executor/executor.py:51` |
| **Phase 3.4 实测：1000 tick 闭环 0.43 s / age=1000（修前 2000）/ 0 校验失败 / 0 回退** | `bridge/loop.py` 实测 |
| **Phase 3.4 实测：默认策略下 `organism.move` 触发 0 次（stress 峰值 0.1461 < 0.55）** | 同上 |
| **Phase 3.4 实测：`suspicion` 峰值 0.1131、终值 0.0（与 §20.13 的 monitor 悬崖一致）** | 同上 |
| **Phase 3.4 实测：跑 100 → 快照 → restore → 再跑 100 与连续跑 200 完全一致** | 同上 |
| **Phase 3.4 实测：`_step_organism()` 20 次不动 RNG，`env.tick()` 一次就动** | 同上 |
| **Phase 4-A 实测：`population=0` 锚点仍是 `54e7f83aa72039a0`（none 模式逐字节不变）** | `tests/test_measured.py` |
| **Phase 4-A 实测：真机 record 500 tick → replay，三份台账逐字节相同，指纹 `212d42ea4169b8f9`** | `python -m simulation.cli run --measured record/replay` |
| **Phase 4-A 实测：`measured` 路径算压力消耗 RNG = 0 次（签名级测试）** | `tests/test_measured.py` |
| **Phase 4-A 实测：`measured.jsonl` 240 B/tick；`metrics.jsonl` +215 B/tick；合计 ≈455 B/tick，与 population 无关** | 500 tick 对比实测 |
| **Phase 4-A 实测：读数恒 `cpu=0.99` → 400 tick 新食物 0 个；恒 0.05 → 正常产生** | `test_a_saturated_cpu_log_starves_the_world_of_new_food` |
| **Phase 4-A 核实：`pressure.cpu` **确实**经 `resources.pressure_multiplier` 闸住生成率** | 读 `soft_environment/resources.py:40-53` |
| **Phase 4-A 核实：`GovernorPressureSource` 从未被 `tick()` 调用（死代码）** | grep 全仓 `GovernorPressureSource` |
| **测试收集数 614 → 654** | `pytest --collect-only` |
| **Phase 4-B 实测：加 `flagged` 后 `population=0` 锚点仍 `54e7f83aa72039a0`（未漂移）** | 直接跑 `SoftEnvironment.start(seed=0, population=0)` + 1000 tick |
| **Phase 4-B 实测：饥饿场景 tick 51 死，`cause=STARVATION`（`life` 说 `STARVED`）** | `initial_food=0` + `food_spawn_interval=1e9` 闭环 |
| **Phase 4-B 实测：`organism_lifespan=100` → **tick 100** 死，`cause=AGE_LIMIT`** | 闭环 |
| **Phase 4-B 实测：威胁线 0.05 → tick 1 发 1 次 `ORGANISM_DETECTED`，生物不死** | 闭环 |
| **Phase 4-B 实测：`HEALTH_ZERO` 不可达 —— 20000 tick 富食 health 只在 96~100 震荡** | `rest→recover` / `rest→idle` 对照，净漂移 +0.193 / +0.0074 per tick |
| **Phase 4-B 实测：1000 tick 动作分布 `search 874 / rest 66 / eat 60`；世界事件 480 条** | `rt.steps` / `env.state.events` 统计 |
| **Phase 4-B 核实：世界事件队列**不含** organism 动作事件（双台账分工，非缺陷）** | 读 `soft_environment/events.py:EVENT_TYPES` |
| **Phase 4-B 裁定：`HEALTH_ZERO` 保留为合法终态但当前不可达；不加被动扣血** | 用户 2026-09-21 裁定（§21.10） |
| **Phase 4-B 实测：唯一"扣得比 `idle` 补得还多"的行为是 `replicate`，且未启用** | `test_health_zero_is_declared_but_currently_unreachable` |
| **Phase 4-B 核实：绊线测试有牙齿（临时启用 `replicate` → 断言失败）** | 同上，猴补丁实测 |
| **裁定 3 实测：`rest→idle` 后 1000 tick 动作 `search 773 / rest 177 / eat 50`** | `population=1`，seed=0 闭环 |
| **裁定 3 实测：`health` 97.700 → 79.660、`energy` 54.589 → 27.078** | 同上 |
| **裁定 3 实测：`population=0` 锚点未漂移；`simulation.cli verify` 指纹不变（改动被隔离在 bridge 层）** | 同上 + `verify --ticks 1000` |
| **裁定 3 实测：`rest→idle` 后 `HEALTH_ZERO` 仍不可达（净漂移 +0.00507/tick）** | 富食 20000 tick |
| **3.4 验收实测：执行链 7 段全通（Observation → Entity → Decision → Validator → Executor → SoftEnv → OrganismState）** | `bridge/loop.py::_step_organism` 单 tick 追踪 |
| **3.4 验收实测：状态库实体类型只有 `food/location/organism/sandbox_process`，**无 `host`** | `StateManager.find_entities()` |
| **3.4 验收实测：视野 12 实体 0 个不可解析（无"看得见但动不了"）** | `sensor.visible_entities` × `get_entity` |
| **⚠️ 3.4 缺口实测：`organism.move → food:...` / `organism.eat → location:...` 均 `ok=True`（类型不符不进 `INVALID_TARGET`）** | `Validator.validate` 直调 |
| **3.4 缺口根因：`_check_target` 的类型检查硬编码给 `_FS_TOOL_IDS`；`ToolSpec` 无目标类型字段** | 读 `ldm/executor/validator.py:113` / `ldm/core/schemas/tool_spec.py:21` |
| **⚠️ 裁定 4 冲突实测：abundance 关闭后 `population=0` 锚点变 `1e235c28a81a9bcc`** | 猴补丁 `resources.abundance_multiplier` |
| **裁定 4 实测：`abundance_multiplier` 无条件生效，基线里把生成率压到 0.375（tick 800）** | 逐 200 tick 采样 |
| **测试收集数 668（`bridge` 31 + 54 全过）** | `pytest --collect-only` |
| **缺口 1 实测：修复后 7/7 非法目标返回 `INVALID_TARGET`，合法路径零误伤** | `Validator.validate` 直调 × 9 用例 |
| **缺口 1 实测：`TARGET_TYPE_BY_TOOL` 键集 == `TOOL_SPECS` 键集；声明类型 ⊆ 4 种真实实体类型** | `test_every_organism_tool_declares_its_target_type` / `test_target_types_match_the_real_entity_types` |
| **缺口 2 实测：`abundance_feedback=False`（默认）→ `1e235c28a81a9bcc`；`=True` → `54e7f83aa72039a0`** | 同一 `_no_organism_fingerprint_with()` 复现，唯一变量是开关 |
| **缺口 2 实测：2a-view 形状 `acb2806b6194227c`（当前）/ `363c64f3d668156d`（legacy，精确等于旧登记值）** | `fingerprint_2a_view` |
| **缺口 2 实测：双基线登记测试 5 条全过；`test_the_two_baselines_are_actually_different` 兼作开关接通性证明** | `soft_environment/tests/test_budget.py` |
| **缺口 2 复核：`snapshot/restore` 仍逐位一致（`3953cb16a105bf75685d7be1cf277dbc`，tick=1000 food=105 proc=31）** | `python -m simulation.cli verify --ticks 1000` |
| **缺口 2 复核：`life/` 冻结基线仍 `[CLEAN]`（12 文件 sha256 全匹配）** | `test_life_baseline_still_clean` |
| **测试收集数 668 → 675（新增 2 条一致性 + 5 条双基线）** | `pytest --collect-only` |
| **3.5 实测：`trajectory_every` 1/10/100 三档 `WorldState`/`OrganismState`/`RNG` 完全一致（指纹均 `8a805e57a598fa55`），行数 300/30/3** | `test_trajectory_every_only_changes_how_many_rows_are_written` |
| **3.5 实测：`every=10` 的每一行与 `every=1` 同 tick 的行逐字段相同（降采样是抽样，不是另一种记录）** | `test_downsampled_rows_are_a_subsequence_of_the_full_trace` |
| **3.5 实测：restore 后 `life_trace` 200 行逐行相同（指纹 `b002c8e9bf96c9e4`）** | `test_life_trace_is_identical_after_restore` |
| **3.5 实测：`Observation.timestamp` 是墙钟 —— 未剥离时 restore 后**只有这一列**不同（真 bug，已修）** | 逐行 diff 定位到 `observation_result.timestamp` |
| **3.5 实测：挂生物前后世界的 RNG 流完全一致** | `test_attaching_an_organism_does_not_disturb_the_world_rng_stream` |
| **3.5 实测：`action_cost` 与 `life.BEHAVIOR_SPECS` 同源（`consume` = 0.20、`adapt` = 1.05、`idle` = 0.30）** | `test_action_cost_matches_the_life_spec` |
| **3.5 实测：`life_trace` 磁盘 1327 B/tick·个体（`every=1`）/ 133 B/tick·个体（`every=10`）；Phase 2a state-only 行是 146 B/tick** | `SimulationEngine.file_stats()`，1000 tick |
| **3.5 实测：`_history` 不进快照 —— 不喂 `history_seed` 时恢复后长度为 0，喂后为 8** | `test_history_can_be_rebuilt_from_the_trace` |
| **3.5 实测：死亡 tick 也有行（`organism_lifespan=5` → 5 行，末行 `alive=False`/`AGE_LIMIT`）** | `test_the_death_tick_is_recorded` |
| **3.5 核实：`simulation.engine` 不拉起 `ldm`/`life`/`torch`/`bridge.loop`（鸭子类型驱动的收益）** | `test_the_engine_does_not_import_the_organism_layer`（子进程） |
| **测试收集数 675 → 696（新增 21 项 3.5 测试）** | `pytest --collect-only` |
| **3.6 核实：`simulation/dispatcher.py` 不存在 —— 计划 §10.2 与 `simulation/__init__.py` 都标它是 Phase 5** | 全仓 grep + 目录列举 |
| **3.6 实测：`idle` 的 `state_delta.energy` 是 -0.48 而非规格里的 -0.30（`metabolism=0.18`）** | 读 `life/organism.py:step` 公式 + 实测 |
| **3.6 实测：`health` 高位有界震荡 —— 300 tick ∈[98.92,100] / 5000 tick ∈[86.58,100] / 20000 tick ∈[82.68,100]，全程存活** | 长跑实测（`every=50/100/500`） |
| **3.6 实测：`lifespan=5` → 5 行，末行 `alive=False`/`AGE_LIMIT`/`executed_action` 非空；死后零动作零状态变动** | `test_a4_*` |
| **3.6 实测：`trajectory_every` 1/10/100 三档 WorldState 指纹均 `8a805e57a598fa55`、energy 均 56.4830、RNG 哈希均 `7bb87ebe52`，行数 300/30/3** | 验收报告脚本 |
| **3.6 实测：`every=10` 的每一行与 `every=1` 同 tick 的行逐字段相同** | `test_a7_sampled_rows_equal_the_full_rows_at_the_same_tick` |
| **3.6 实测：restore 前后 `life_trace` sha256 均 `6a5b25e0…581ffeac`（逐行相同）** | 验收报告脚本 |
| **3.6 实测：不喂 `history_seed` 时读 history 的策略**真的分叉**（测试有牙齿）；喂后逐字段一致** | `test_history_sensitive_policy_diverges_without_the_trace` / `test_history_rebuilt_from_the_trace_removes_the_divergence` |
| **3.6 实测：`trace` 跨进程逐字节相同（挡掉 `hash()` 加盐类不可复现源）** | `test_the_trace_is_stable_across_processes` |
| **3.6 核实：`bridge/loop.py` 无任何随机源（无 `random` / `numpy` / `urandom`）→ 生物**根本没有**自己的 RNG** | `test_a5_the_organism_has_no_rng_source_of_its_own`（源码级） |
| **3.6 实测：`population=0` 与 `population=1` 的 Environment RNG 流完全相同** | `test_a5_population_zero_and_one_share_the_same_env_rng_stream` |
| **3.6 实测：死后 `steps` 只在首次追加一条（原实现每 tick 追加 → 长跑内存泄漏）** | `test_a4_dead_organism_takes_no_further_action` |
| **3.6 加固实测：修复前裁掉尾部 skip 后 `trace_fields()` 吐出死前那行（`executed_action='organism.search'`）；修复后恒为 `None`** | 有界缓冲探针（§21.16） |
| **3.6 加固实测：`trace_fields()` 源码已不含 `self.steps`** | `test_a4_trace_fields_is_written_by_the_step_not_read_from_a_buffer`（源码级） |
| **3.6 加固实测：生产入口 `engine.resume_organism()` → history=8 且行为/指纹均与连续跑一致；裸构造 → history=0 且两者都不一致** | 引擎层 A/B（split=100, 200 tick） |
| **3.6 加固实测：`resume_organism` 对世界是纯的（指纹与 tick 不变），缺日志时 history 为空不报错，世界无生物时 `KeyError`** | `test_resume_organism_is_pure_with_respect_to_the_world` 等 |
| **3.6 核实：`simulation/engine.py:59` 模块级 `from bridge import metabolism` 是 2b-B 既有导入；`import simulation.cli` 后 `bridge` 在 `sys.modules` 但 `bridge.loop`/`ldm`/`life`/`torch` 均不在** | 子进程 `sys.modules` 探针 |
| **裁定 5 实测：`st.measured` 全仓只有 1 个写入点（`environment.py:206`）** | 正则扫描 `soft_environment/*.py` |
| **裁定 5 实测：`none` 模式下 `st.measured is None` 且 `measured` 不在 `state.to_dict()` 里 → 与 2a 逐字节一致** | `state.to_dict()` 键集探针 |
| **裁定 5 实测：`state.counters = {'food': 27, 'proc': 14}`（run 50 tick）且进快照 → restore 后序列继续** | 快照 dict 探针 |
| **裁定 5 实测：`tick()` 九步里不含 governor；`pressure.mode='governor'` 在 `start()` 抛 `NotImplementedError`** | `inspect.getsource` + `pytest.raises` |
| **裁定 5 实测：7 个核心模块（environment/state/resources/processes/pressure/events/config）不含 `psutil`/`/proc/`/`getpid`/`st_ino`/`st_mtime`/`import uuid`** | 源码扫描（参数化） |
| **裁定 5 踩坑：`food_ttl_range=(300,900)`，第一版测试只跑 200 tick → 回收计数仍为 0（假绿）** | 实跑修正为 1000 tick |
| **裁定 5 踩坑：源码扫描用 `"psutil" in src` 被 `__init__.py` 的 docstring 误判；判据须是 `import psutil`/`psutil.`（区分"提到"与"调用"）** | 实跑修正 |
| **测试收集数 696 → 763（新增 67 项 3.6 测试：e2e 39 + restore 12 + determinism 16）** | `pytest --collect-only` |
| **裁定 B 实测：三档姿态 `activity` 均值 = 0.2304 / 0.5000 / 0.8431，比值恰为 `POSTURE_MOD[p][0]`** | `runtime.steps[i].effect.activity` |
| **裁定 B 实测：`stress` 峰值 latent `0.0` / aggressive `0.0213`（负 risk 走 `risk_mult`，latent ×1.80 衰减最快）** | 快照逐字段 diff |
| **裁定 B 实测（两面夹证）：life 侧 `consume` 三档 = `+1.2436 / +2.3260 / +4.4908`；bridge 侧 `eat` 三档全为 `+12.6050`，且 `12.785 - 0.18 = 12.605` → 精确坐实 C5 绕过** | 直调 `life.Organism.step` + E2E `organism.eat` |
| **裁定 B 实测：同动作序列（106 search / 7 eat / 87 rest）下 energy/health 三档完全相同，**只有 `stress` 不同**** | `survive_policy` + posture overlay |
| **裁定 B 实测：`suspicion` 单向归零 —— 最有利检出的策略（每 tick eat + aggressive）跑 3000 tick，峰值停在初值 0.1142、末值 0.0、`flagged=False`** | 长跑探针 |
| **裁定 B 实测：`monitor ∈ [0.1185, 0.292]`；净增需 `(activity+risk) > 4.20`（monitor=0.1185）或 `> 1.41`（monitor=0.292），实测上界 ≈1.53** | 阈值计算 + 长跑实测 |
| **裁定 B 核实：`compute_fitness` 只被 `life/env.py` 调用，`bridge/` 与 `simulation/` 均无引用 → fitness 通道未接线** | 全仓 grep |
| **裁定 B 核实：规则策略（不发 `posture`）指纹 `73f82ded36b56dab` 与 3.6 登记值一致 → 纯加法零回归** | `OrganismRig` 100 tick |
| **裁定 B 踩坑：`POSTURE_MOD` 是 `tuple[float,float,float]` 不是 dict，按 `v["activity"]` 取值直接 `TypeError`** | 实跑修正 |
| **裁定 B 踩坑：探针设 `trajectory_every=200` 却用台账行统计动作次数 → `eat=0` 假结论；全量计数须用 `runtime.steps`** | 实跑修正 |
| **裁定 B 踩坑：决策上下文里 `observation.nearby` **只有计数**（`food_count`），实体 id 在 `context["state"]["entities"]`** | 结构探针 |
| **测试收集数 794 → 817（新增 23 项 posture 测试：架构规则 3 + 两条硬规则 5 + 值域 3 + 时序 2 + 可复现 4 + 中途切换 1 + 下游通道 5）** | `pytest --collect-only` |
| **Phase 4 侦察实测：`ModelConfig().tool_ids` 里 organism 工具个数 = 0（共 9 个 fs/net 工具）；复刻 `_context_tools` → 过滤后为空 → 回退分支 `[t for t in cfg.tool_ids if t != "finish"]`（**更正**：回退的是 `cfg.tool_ids`，不是"dataset 全表"）** | 直调 `ModelConfig` + 读源码 |
| **Phase 4 侦察实测：`apply_action(binding, "filesystem.read"/"process.inspect"/"network.sockets")` 全部 `ToolError: not an enabled organism action`；对照 `organism.search` → `adapt`** | 真实 `OrganismRig._binding` |
| **Phase 4 侦察实测：`data_v2/train.jsonl` 65,031 条样本工具分布 = filesystem/process/network 九个 + `None`(16000)，**organism.\* = 0 条**** | 逐行 json 统计 |
| **Phase 4 侦察实测：两侧 `TARGET_TYPE_BY_TOOL` 在 `organism.move`/`organism.eat` 上一致（无漂移），但此前无跨层测试** | 直调两侧 dict 比对 |
| **Phase 4 侦察踩坑：两张同名 `TARGET_TYPE_BY_TOOL` 的"无 target"写法**相反**（LDM 省略键 vs bridge 显式 `()`）** | 源码比对 |
| **Phase 4 侦察核实：`to_decision_context` / `history_entry` 的 docstring 明写它们**刻意产出 LDM 数据集格式**（`_is_dataset_context` / `_hist_positions` 读的就是这些键）** | `bridge/sensor.py` 源码 |
| **Phase 4 侦察核实：`_step_organism()` **丢弃** policy 返回的 `arguments`，用 `act.instantiate_arguments` 重建；与 LDM 的 `_instantiate_arguments` 是两条独立实现，无测试锁** | `bridge/loop.py:432` |
| **Phase 4 侦察核实：`runs/exp_life_imitation.py` 只写 JSON 报告、**不保存策略产物**（仍成立）** | `grep torch.save` |
| **Phase 4 侦察【更正】实测：`runs/exp_large_001`、`runs/exp_v2_001`、`runs/exp_v2_hn_001` 各有一个 **可加载的 41,661,615 B ckpt**（`config`+`modules`），参数量 **10,408,859**；`tool_ids` 仍是那 9 个 fs/net 工具 → **能挂载、驱动不了生物**（初稿"无可挂载 ckpt"作废）** | `torch.load` 三个 ckpt |
| **Phase 4 侦察【更正】实测：`ModelConfig.max_actions = 16`（**不是** `len(tool_ids)`）；ckpt 里 `action_head.proj.weight = (16, 256)`、`bias = (16,)` → **换工具表不需要改模型结构**，只需重训/换头。初稿"换表必须重训（隐含动架构）"成本被高估** | 读 `ModelConfig` + ckpt 形状 |
| **Phase 4 侦察实测：`ldm` 的 `RuleBasedModel.decide()` 是目标分派式，只认 6 个 goal（READ_CONFIG/READ_FILE/FIND_FILE/LIST_DIRECTORY/IDENTIFY_PORT_OWNER/INSPECT_PROCESS/PORT_OWNER_DETAILS），其余一律 `_finish("unknown_goal")` → **它不能当生物的规则脑**** | `ldm/model/decision_model.py:62` |
| **Phase 4 侦察实测：`TorchDecisionModel.decide(ctx)` 就是 `Decision(**self.decode_batch([ctx])[0])` → 走 `_context_tools`，故阻塞 1 对 `decide` 同样成立** | 同上 |
| **测试收集数 817 → 818（新增 1 项跨层一致性锁；实测三种漂移全会炸）** | `pytest --collect-only` + junitxml |
| **Phase 4 探针实测：真实 organism context = `['history','state','task','tools']`；`tools` 是那 4 个 organism 工具；`task.goal='SURVIVE'`；12 个实体类型 = `food`/`location`/`sandbox_process`（**无 organism 类型实体**，与"不含自己"一致）** | `OrganismRig` 录制策略收到的真 context |
| **Phase 4 探针实测【新陷阱】：`load_state_dict()`（`decision_model.py:718`）用 ckpt 的 `config` 覆盖 `self.cfg` → 构造时传的 `tool_ids` **被静默撤销**，`_context_tools` 又回那 9 个 fs/net 工具；只在**加载后**覆盖才生效** | 直调 `TorchDecisionModel` |
| **Phase 4 探针实测：同一 ckpt 对 60 个 organism context 的解码分布 = `{organism.rest:1, None:59}`（`None`=`finish`），action logits 极差均值 **18.94** → 失败模式是"**自信地选 finish**"，不是随机；对照 dataset context 分布正常（process.inspect 70 / filesystem.list 50 / …）** | `decode_batch` 实测 |
| **Phase 4 探针实测【决定性】：冻结 encoder 的 pooled 特征两两余弦 —— organism context **mean 0.9732**（min 0.3315）vs dataset context **mean 0.2296**（min −0.5571）→ 生物状态被压到近乎同一点，分辨率约剩 1/4 → **路线 B（只换头）证据不利，路线 C 否决** | `_forward_features` pooled 统计 |
| **Phase 4-A 训练实测：`xs`（38,339 参数，12 epoch，181 s）valid action accuracy = 1.0；多数类基线 0.622；三类召回全 1.0；预测直方图与标签逐个数字相等** | `runs/exp_organism_xs/report.json` |
| **Phase 4-A 修前对照（保留）：valid acc 0.6245（基线 0.622），召回 `eat 0.0` / `rest 0.0074` / `search 1.0` —— 教科书式多数类塌缩** | `runs/exp_organism_xs_broken_input/report.json` |
| **Phase 4-A 决定性探针：只改 `self` 的 hunger / health / energy / stress / location 五个字段，模型 token 序列**逐字节相同**；改 `entities[0].attributes.energy` 则序列变化 → `state.observation.self` 从不进输入** | `D:/tmp/probe_input.py` |
| **Phase 4-A A/B 实测（6,000/2,000，10 epoch）：`binned` 0.999 / `raw` 0.582 / `numeric_raw` 0.6405 / `numeric_norm` 0.625 / 不打补丁 0.578（多数类基线 0.578~0.622）→ token 通道能解，`num` 数值通道解不了** | `D:/tmp/probe_selfpos.py` |
| **Phase 4-A target 头实测：valid 的 `eat` 子集（n=76）动作对 1.0、**目标对仅 0.0395**（预测散在 15 个 food id 上）；`BCTrainer` 报的 `target_accuracy=0.962` 被 None 样本淹没** | `runs/eval_organism_brain/report.json` |
| **Phase 4-A 闭环实测（held-out seed 200–207，各 1000 tick）：教师 8/8·8000/8000；Brain 7/8·7108/8000；Brain+教师目标 7/8·7634/8000；**首次与教师分歧 tick 中位数 6 → 636**；三者 Validator 拒绝率 / fallback 率 / 无效动作数全为 0** | 同上 |
| **Phase 4-A 教师分支可达性实测：`organism.move` 0/10000；`health<55` 命中 0 次（最低 86.62）、`stress>0.55` 命中 0 次（峰值 0.1490，差 0.4010）→ 两分支**结构性不可达**；`data/organism` seed 7 因此 tick 281 饿死（`STARVATION`，energy −1.085）** | `D:/tmp/probe_branches.py` + `data/organism/dataset_meta.json` |
| **Phase 4-A 零影响验证：`data/organism/{train,valid}.jsonl` 的 sha256 与 `dataset_meta.json` 记录**完全一致**（`4603f561…` / `8ab04fec…`）→ 加 `self` 位置的编码改动没有碰数据** | `data/organism/dataset_meta.json` |
| **Phase 4-A 回归锚点：`cli verify --population 0` 指纹 `1e235c28a81a9bcc132a7780a44f6429`，与既有锚点一致，逐位 MATCH；`life-baseline-phase13` `[CLEAN]` 12 文件** | `cli verify` + `freeze.py verify` |
| **Phase 4-A 全量测试：873 tests / failures=0 errors=0 skipped=0（78.3 s）** | `pytest --junitxml` |

---

## §21.21 Phase 4-B Step 1–5：`move` 的教师覆盖修复（R4 两条分支并存，2026-09-22）

### 裁定（用户 2026-09-22 锁定 R4）

```
move
├── 分支 A：资源压力 → 迁移觅食
└── 分支 B：暴露压力 → 逃逸 / 转移
```

> **两个原因，共享同一个 `organism.move`；而不是创造两个 Action。**

用户明确否掉另外三条路：

| 方向 | 为什么不是它 |
|---|---|
| R2 换语义为"迁移觅食" | 会把已有的**威胁/暴露 → 移动**含义丢掉 → 变成 `move ≈ 找食物`，而不是 `move ≈ 改变空间位置以改善生存状态` |
| R3 只暴露真实暴露度信号 | 方向对但**单独不够**：exposure 修好了，`food = 0 → 原地 search → 饿死` 仍然存在 |
| R1 只修字段语义 | 最多解决"这个变量叫什么、量纲是什么"，但**行为触发机制缺了一半** |

硬纪律（用户原话）：

> **R4 不意味着给 `move` 加两个"随便触发"的规则。**
> 生物不是因为"代码规定这一 tick 要移动"才移动，而是因为**世界状态使移动成为合理的生存行为**。

```
┌─ Resource Need ─┐
World ───────┤                 ├──→ MOVE
             └─ Exposure Need ─┘
```

另外一条：**"不可持续" ≠ `food == 0`** —— 否则生物会在食物瞬时空窗时疯狂迁移。

### Step 1：`move` 的原始语义 = **躲避暴露**（三条独立证据）

| 层 | 证据 | 语义 |
|---|---|---|
| `life` 侧 | `bridge/actions.py:119` `"organism.move": "hide"`；`hide = BehaviorSpec(energy=-0.55, health=+0.04, risk=-0.022, activity=0.00)` | **低活动 + 降暴露**（`life` 没有 move，取最接近的替代） |
| 世界侧 | `bridge/actions.py:441-443` `rec.location = target_zone` | **真实的 zone 迁移**（不是纯行为映射） |
| 教师侧 | `bridge/loop.py:237` 注释"挪走躲一下" | 触发条件是**暴露度过高** |

**所以原语义是「暴露度过高 → 挪走躲一下」（躲避），不是觅食迁移。** 这正是 R4 要保留的分支 B。

### Step 2：`stress` 的真实量纲 —— **字段名争用**

`soft_environment/state.py:84,91` 明文声明 `life.OrganismState.risk` ↔ `OrganismRecord.stress`
**同一语义：暴露度**（唯一改名，有意为之）。但是：

| 环节 | 代码 | 事实 |
|---|---|---|
| 出生时 | `soft_environment/environment.py:168` | `stress = round(st.pressure.environment_pressure, 4)` —— **世界量** `(cpu+memory)/2`，**且只写一次**，与上面那句文档**矛盾** |
| 进 `life` | `bridge/organism.py:91` `to_life_state`: `risk=rec.stress` | `st.risk` 继承出生压力 → **`OrganismConfig.risk_start = 0.35` 是死参数**（从未生效） |
| 出 `life` | `bridge/organism.py:113` `write_back`: `rec.stress = st.risk` | 每 tick 再抄回来 |

→ `stress` 是一个**由世界压力播种、随后被 risk 动力学单向衰减**的量。

### Step 3：自然运行中 `stress` 的实测分布 —— **结构性不可达**

探针：`D:/tmp/probe_stress_dist.py`（3 场景 × 8 seed × ≤1500 tick）、
`D:/tmp/probe_stress_trace.py`（4 seed × 900 tick 时间序列）。

| 场景 | ticks | 存活 | p50 | p99 | max | `>0.55` 次数 |
|---|---|---|---|---|---|---|
| baseline | 10782 | 7/8 | **0.0** | 0.0934 | **0.149** | **0** |
| depleting（`food_spawn_batch=(0,0)`） | 1465 | **0/8** | **0.0** | 0.1334 | **0.149** | **0** |
| scarce_depleting（初始 4 个） | 663 | **0/8** | **0.0** | 0.1398 | **0.149** | **0** |

**三场景 max 恰好都是 0.149** → 硬上界。时间序列（seed 0）：

```
tick 1..7 : 0.1461 → 0.1401 → 0.1341 → 0.1281 → 0.1221 → 0.1161 → 0.1101   （每 tick −0.006 = adapt 的 risk）
tick 8    : 0.1221                                                           （+0.012 = consume 的 risk）
tick 35   : 0.0  ← 此后**永久 0**
```

`max_single_tick_rise = 0.012`；`rise ≥ 0.02` 次数 = **0**。
唯一正贡献是 `consume +0.012/tick`（balanced）；`replicate +0.030` **未启用**；
主导行为 `adapt −0.006` / `idle −0.004` / `hide −0.022` **全为负**。

**结论：`stress > 0.55` 结构性不可达 —— 不是调参问题。**
把 `0.55` 改成 `0.14` 会在 **tick 1 每次都触发**（= 用户禁止的"无意义乱走"）。

**`0.55` 的出处**：`life/policies.py:93-94` `high_monitor = 0.55` / `hide_above_susp = 0.55`
—— 是 **monitor / suspicion 域**的阈值，而 `HeuristicPolicy` 在高怀疑度下正是返回 `hide`。
**教师把 suspicion 域的阈值抄进了 risk 域。**

### Step 3 附加：迁移到底有没有用（Step 4 的输入）

| 场景 | "当前 zone 食物 = 0" tick | 其中他处有食物 | 有用率 |
|---|---|---|---|
| baseline | **0** | 0 | — |
| scarce_depleting | 289 | 50 | 0.173 |

hunger 阈值扫描（scarce_depleting）：`0.25` → 328 触发 / 87 有用（0.265）；
`0.45` → 188 / 7（0.037）；`≥0.60` → **0 有用**。
**阈值越高越晚，他处也没食物了。**

### Step 4：两个谓词（交付物 `bridge/needs.py`）

```python
should_move = need_move_resource(...) or need_move_exposure(...)
```

- **纯函数、零 import、只读观测**，不读 RNG / 历史，不写状态 → 可独立单测、可在数据集里逐行回放。
- 判定（`needs.py`）与动作组装（`loop.py`）分开 —— 这样判定能被独立测试，
  也能在数据集里当特征用。
- `survive_policy` 里 `move` 排在 `rest`(health) 之后、`search` **之前** ——
  **这正是不再"search 空烧"的关键**。

**分支 A（资源）** 三条件同时成立：

```
① 本地不可持续    here_energy <= max(local_energy_floor, burn_per_tick × min_autonomy_ticks)
② 迁移有收益      elsewhere_energy >  other_energy_floor
③ 确实需要能量    hunger > hunger_floor
```

② 是**防抖**关键：不许迁到空 zone（否则"迁移觅食"变成"迁移挨饿"）。

**分支 B（暴露）**：`stress > 0.55`（**原值，故意不改**）且视野内有别的 zone。
保留它是为了不让"威胁/暴露 → 移动"这条生物学含义被 R4 挤掉。

**默认余量 = `min_autonomy_ticks = 20`**（`20 × 0.48 = 9.6` 能量）——
**严格低于单个食物的最小能量**（`food_energy_range[0] = 10.0`）。
即"本地只要还有**一个**可吃的食物，就不算不可持续"。
这不是保守，而是**被策略自身的优先级结构逼出来的**：`eat` 优先于 `move`。
有测试锁住这个不等式（`test_the_default_margin_stays_below_one_food_quantum`）。

### Step 5：双向验收实测（3 场景 × 8 seed × 900 tick）

| 臂 | 迁移总数 | 命中 seed | 目标 zone 有食物 | 存活 tick | 存活 seed |
|---|---|---|---|---|---|
| `baseline__r4_off`（R4 前） | 0 | 0 | — | 6582 | 7/8 |
| **`baseline__auto0/10/20`** | **2** | 2 | **1.00** | **7200** | **8/8** |
| `baseline__auto40` | 6 | 4 | 1.00 | 7200 | 8/8 |
| `depleting__r4_off` | 0 | 0 | — | 1465 | 0/8 |
| `depleting__auto0/10/20` | 3 | 3 | 1.00 | 1577 | 0/8 |
| `depleting__auto40` | **233** | 7 | 1.00 | **2513** | 0/8 |
| `scarce_depleting__r4_off` | 0 | 0 | — | 663 | 0/8 |
| `scarce_depleting__auto0/10/20` | 6 | 6 | 1.00 | 661 | 0/8 |
| `scarce_depleting__auto40` | 58 | 6 | 1.00 | 682 | 0/8 |

**验收结论（用户的双向判据）**：

- ✅ **不需要迁移时不乱走**：`baseline` 里 7200 tick 只迁移 **2** 次（动作占比 0.03%），
  且两次目标 zone **都有食物**（有用率 1.00）→ 不是"无故乱走"。
- ✅ **需要迁移时可达**：`depleting` / `scarce_depleting` 里 `move` 进入可达分支，
  6–233 次，有用率 1.00。
- ✅ **副作用是正面的**：`baseline` 存活 **6582 → 7200**、**7/8 → 8/8**
  —— R4 之前那唯一一例饿死消失了。
- ✅ **暴露分支仍不可达**（`stress ≤ 0.149 < 0.55`）—— 这是**预期**，
  保留原语义、等信号修好，不是缺陷。

**为什么默认不用更大的余量（实测反证）**：`auto40`（`19.2` 能量）**跨在食物能量量子
（10~30）之内**，于是"迁不迁"取决于那个食物随机抽到多少能量 →
`depleting` 每 seed 迁移数 `[84,3,4,5,0,35,75,27]`（0~84）→ **脆弱、不可解释**。
`auto0/10/20` 三者行为**完全相同**（`9.6` 落在量子之下）。

### 交付物与源码改动（全部纯加法，未动 `life/`）

| 文件 | 改动 |
|---|---|
| `bridge/needs.py` | **新建**：`MoveNeedConfig` / `ZoneEnergy` / `need_move_resource` / `need_move_exposure` / `move_need` / `should_move` / `move_target` |
| `bridge/loop.py` | `survive_policy` 改为调用 `needs`；新增 `make_survive_policy(cfg)`（让参数可扫）；新增 `from bridge import needs as nd` |
| `bridge/__init__.py` | 11 个新惰性导出 + `make_survive_policy` |
| `bridge/tests/test_needs.py` | **新建**：39 个测试（含跨层一致性锁与两个语义锁） |
| `simulation/tests/_rig.py`、`bridge/tests/test_loop.py`、`simulation/tests/test_organism_e2e.py` | docstring 更新（旧文案只说"stress 到不了 0.55"，现在要说两条分支） |

**未动**：4 个工具 ✅ / `life/` ✅ / posture ✅ / target head ✅ / 暴露分支阈值 `0.55` ✅。

### 两条被测试抓出来的真实设计缺陷（值得记住）

1. **`other_zones` 与"有食物的 zone"混为一谈** → "视野内有别的 zone 但都没食物"时
   暴露分支**误判为无处可逃**。已拆成 `other_zones`（可达）与 `other_zones_with_food`（收益）。
2. **`here is None`（旧数据集形状）时把本地食物算成他处** → 凭空产生迁移理由。
   已加保守短路：不知道自己在哪 → 全零。

### 复现

```bash
python D:/tmp/probe_stress_dist.py     # Step 3：stress 分布（3 场景 × 8 seed）
python D:/tmp/probe_stress_trace.py    # Step 3：stress 时间序列 + 阈值扫描
python D:/tmp/probe_move_r4.py         # Step 4/5：参数扫描 + 双向验收
python -m pytest bridge/tests/test_needs.py -q
```

⚠️ 本环境跑这些探针必须用系统 Python（`D:/Python/python.exe`）——
托管 `3.13.12` 没有 `pydantic`，任何 `import bridge` 的脚本都起不来。

### 下一步（按用户既定顺序）

```
① Teacher coverage（本轮：move 的资源分支已可达）✅
② 重新生成完整 4-action dataset
③ 重新训练 / 评估 action
④ 修 target representation / capacity
⑤ 再做 Brain E2E
```

另有一项用户已裁定的**独立**修复项：**只修 `risk_start` 死参数**
（让 `risk` 从 `cfg.risk_start` 起步，而不是继承出生时的世界压力）。
它**改观测数值** → 必须与数据集重生成（②）一起做，不能插在教师未定之前。

---

## §21.22 Phase 4-B 附加修复：`risk_start` 死参数（跨域污染，2026-09-22）

§21.21 末尾列为待办的"独立修复项"——**只修 `risk_start` 死参数**（用户裁定，最小改动）
——本节已完成。它**改观测数值**，所以按计划与数据集重生成（②）之前先做掉。

### 根因：一个世界量被写进了生命域字段

| 环 | 代码 | 事实 |
|---|---|---|
| 声明 | `soft_environment/state.py:84,91` | `OrganismRecord.stress` **就是** `life.OrganismState.risk`（**暴露度**），唯一的改名 |
| 污染 | `soft_environment/environment.py:168` | 出生时写 `stress=round(pressure.environment_pressure, 4)` —— 那是**世界量** `mean(cpu, memory)`，只写一次 |
| 传导 | `bridge/organism.py:91` | `to_life_state`: `risk=rec.stress` → `st.risk` 继承出生压力 |
| 后果 | `life/organism.py:92` | `Organism.reset()` 里的 `risk=self.cfg.risk_start` **从不生效** → `risk_start = 0.35` 是**死参数** |
| 固化 | `bridge/organism.py:113` | `write_back`: `rec.stress = st.risk` 每 tick 覆盖 → 污染值成为事实起点 |

### 修法：软环境侧用字面量镜像 life 初值 + 跨层测试放 bridge

`soft_environment` **不能 import `life`**（`test_environment.py::test_soft_environment_does_not_import_life`
扫的是整个目录树的 `*.py`，**含 `tests/`**），所以只能写字面量 ——
这与同函数里已有的 `energy = 62.0` / `health = 100.0`（照抄 `energy_start` / `health_start`）
是同一套路。一致性测试因此必须放在 `bridge/tests/`（与 `SUSPICION_MAX` 同一先例）。

```python
# soft_environment/config.py
DEFAULT_ORGANISM_RISK_START: float = 0.35   # == life.OrganismConfig.risk_start

# soft_environment/environment.py::_create_organism
stress=DEFAULT_ORGANISM_RISK_START,          # 原来是 round(st.pressure.environment_pressure, 4)
```

| 新增测试 | 位置 | 锁什么 |
|---|---|---|
| `test_newborn_organism_starts_at_the_life_side_initial_risk` | `soft_environment/tests/test_environment.py` | 出生 `stress` == 常量；并断言夹具前提 `出生压力 != risk_start`（保证判别力） |
| `test_newborn_stress_matches_the_life_side_risk_start` | `bridge/tests/test_organism.py` | 跨层常量相等 |
| `test_the_organism_seed_is_the_life_side_start_end_to_end` | 同上 | **接线**：真环境出生的个体物化后 `risk == risk_start` |

### 实测：修好了语义，**没有**修好可达性

| 指标 | 修前 | 修后 |
|---|---|---|
| 出生 `rec.stress` | 0.1461（= 出生世界压力） | **0.35** |
| 观测 `stress` 首值 | 0.1461 | **0.35** |
| 观测 `stress` 上界 | 0.149 | **0.35** |
| `stress > 0.55` 命中 tick 数 | 0 | **0**（缺口 0.4010 → 0.2000） |
| 轨迹形状 | 单向衰减，−0.006/tick，`consume` 处 +0.012 | **完全相同**（只是起点抬高） |

修后前 12 个 tick：`0.35 → 0.344 → 0.338 → 0.332 → 0.326 → 0.32 → 0.314 → 0.326(eat) → 0.322 → …`

**分支 B 仍然结构性不可达。** 缺的是**增长通道**：`risk` 唯一的正贡献是
`consume +0.012/tick`（且 `replicate +0.030` 未启用），而 `adapt −0.006` / `idle −0.004` /
`hide −0.022` 全是负的 → 出生值即上界，之后单调归零。
**要让它可达必须给这个信号接上真实增长通道，不是改 0.55。**

### ★ 决定性事实：R4 验收表**逐字节不变**

用同一探针（`D:/tmp/probe_move_r4.py`，3 场景 × 5 臂 × 8 seed × 900 tick）在修复前后各跑一遍，
两份 `report.json` 的 **sha256 完全相同**（`58dc18b5c1816ccb…`）——
**15 个臂的 move 数 / 有用率 / 存活 tick / 存活 seed 全部一字不差。**

为什么行为中性：`risk` 只喂两处 —— ① `suspicion += monitor·(activity+risk)·detect_k`
② 那个不可达的分支 B 谓词。`suspicion` 全程远低于威胁线 1.00 → **不触发任何威胁事件**；
`risk` 也**不进任何死因**。所以它是一次**语义修复**（消掉跨域污染与死参数），
**不是行为修复** —— 这一点必须如实记录，不能包装成"修完就更能活"。

### 回归

- 全量：**915 tests / failures=0 / errors=0 / skipped=0**（912 + 3 新增）
- `cli verify --ticks 1000 --population 0` → `1e235c28a81a9bcc132a7780a44f6429` **逐位 MATCH**
  （population=0 时 `_create_organism` 从不被调用，本修复对它**永久免疫**）

### 复现

```bash
D:/Python/python.exe -m pytest -q --junitxml="D:/tmp/junit_full.xml"
D:/Python/python.exe -m simulation.cli verify --ticks 1000 --population 0
D:/Python/python.exe D:/tmp/probe_move_r4.py     # 修复前后 report.json sha256 应相同
```

### 下一步

① Teacher coverage ✅（含本节）→ **② 重新生成完整 4-action dataset**（现在可以开始了）
→ ③ 重新训练 / 评估 action → ④ 修 target representation / capacity → ⑤ Brain E2E

---

## §21.23 Phase 4-B ②：重新生成完整 4-action dataset（2026-09-22）

生成器 `python -m simulation.organism_dataset --out data/organism`，教师 = R4 之后的
`bridge.loop.survive_policy`。

### 验收（用户定的三条判据）

| 判据 | 结果 |
|---|---|
| 4 个工具全部非零 | ✅ `unreachable_actions = []` |
| 确定性（同参数重跑 sha256 相同） | ✅ 三个文件逐位相同 |
| `move` 远少于 `search` | ✅ 2 vs 5181 |

### 数据

| split | 行数 | 直方图 |
|---|---|---|
| train（seed 0–7） | **8000** | `search 5181 / rest 2493 / eat 324 / **move 2**` |
| valid（seed 100–101） | **2000** | `search 1244 / rest 680 / eat 76 / **move 0**` |
| rejected | **0** | — |

```
train.jsonl    8765d4875b15be6eb8ec700bb4f5aaa4b299ab0f09312bc48183a31aa6e18f2a
valid.jsonl    210c85d086a44a5c5d9e2965672f5e7c3dd394526cce0594422de56d1a46dd52
```

确定性验到**三个不同输出目录**（`D:/tmp/org_ds_v2`、`D:/tmp/org_ds_v2_rerun`、`data/organism`）
sha256 全同 → **输出路径没泄进数据**（`_traces/` 不影响样本）。

### 与 Phase 4-A 旧数据集的差异（两条都是 R4 的直接后果）

| 项 | 旧（已归档） | 新 |
|---|---|---|
| train 行数 | 7282 | **8000** |
| `unreachable_actions` | `['organism.move']` | **`[]`** |
| seed 7 | tick 281 饿死 | **活满 1000 tick** |

行数差 **718** = seed 7 原先丢掉的那段 → **R4 修好了那个饿死，数据集补齐**。
valid 直方图与旧版**完全一致** —— 印证 §21.22 的结论（`risk_start` 只改观测不改动作）。

### 两条 `move` 样本的生物学依据

| seed | tick | target | hunger | stress |
|---|---|---|---|---|
| 6 | 114 | `location:zone_07` | 0.3115 | 0.0120 |
| 7 | 185 | `location:zone_00` | 0.3404 | 0.0120 |

都是**资源分支**（`stress` 低），target 是真实 `location`，且通过 Validator。

### ⚠️ 局限：`move` 类别不可学（`move` = 2/8000 = 0.025%，valid 里 0 条）

对 ③ 的直接影响：类先验 0.025% → 预期 `move` recall ≈ 0；valid 无 `move`
→ **无法在 valid 上评估 `move` 召回**。

**这不是 bug，是世界本身的稀疏性**（默认世界本地食物几乎不枯竭）。
**不接受人为补 `move` 样本**（用户已否决：那是伪造覆盖）。
正当做法是让数据集包含**资源压力场景**使 `move` 获得有依据的样本量 ——
但这会改变训练分布，**属设计决策，需裁定后才做**。

### 归档

旧数据集**不可复现**（旧教师 + 旧 `stress` 起点）→ 整体重命名归档为
`data/organism_phase4a_pre_r4/`（`runs/exp_organism_xs` 用的就是它）。

### 下一步

③ 重新训练 / 评估 action（不动 `hidden_size`、不改 entity encoding）
—— 预期 3 个动作仍到 ~1.0，`move` recall ≈ 0。

---

## §21.24 Phase 4-B ③-1：自然分布基线（`move` 会不会被自动忽略，2026-09-22）

用户裁定 ③ 拆成两次实验。③-1 = **自然分布基线**，目的**不是**证明 `move` 学会了，
而是回答："**在真实自然分布下，LDM 会不会因为 `move` 极度稀疏而自动忽略它？**"

命令：`python runs/train_organism_brain.py --preset xs --epochs 12 --out-dir runs/exp_organism_xs_natural`
（38,339 参数 / 12 epoch / 1500 step / 254.3 s）

### 结论：**会，而且是彻底忽略**

**10000 条样本（train 8000 + valid 2000）里，模型预测 `move` 的次数 = 0。**
train 里那 2 条真实 `move` **全部被判成 `search`**。

| | valid（2000） | train（8000） |
|---|---|---|
| accuracy | **0.997** | **0.9996** |
| 多数类基线 | **0.622** | **0.6476** |
| 预测分布 | `search 1245 / rest 685 / eat 70 / **move 0**` | `search 5183 / rest 2494 / eat 323 / **move 0**` |
| `move` support | **0** | **2** |
| `move` recall | **N/A**（无正样本） | **0.0000** |
| `move` precision | **N/A** | **N/A**（从未预测） |
| `rest` recall / `search` recall | 1.0 / 1.0 | 1.0 / 1.0 |
| `eat` recall | 0.9211 | 0.9969 |

`move` 混淆：`move → search 2`（两条全被吸收进 search）。

### 三个必须分开讲的结论

1. **valid 的 `move recall = N/A` 是数据的属性，不是能力失败** —— 分母为 0。
   **不许**写成"`move` recall = 0 所以能力不行"。
2. **train 的 `move recall = 0.0000` 才是真结论**（有 2 条正样本，2 条全错），
   再加上 **0/10000 次预测** → 模型**根本没有输出 `move` 的能力**。
3. **它同时不是退化模型**：accuracy 0.997 ≫ 基线 0.622。精确说法是
   **"学会了 3 个动作，无法表达第 4 个"**。

### 报告层的一处加法（不改训练）

`runs/train_organism_brain.py::confusion()` 现在把**声明动作空间**
（`ORGANISM_TOOLS`）并进 `classes`。否则"既没标签、也没被预测"的工具会**整行消失**，
读者无法区分"recall = 0"和"根本没被统计"。并进来后它会显式出现，
`support=0 → recall=None`（即 **N/A**）。

### 不做

不动 `hidden_size`、不改 entity encoding（属 ④）；不污染自然分布；不把 `move` 缺席当能力失败。

---

## §21.25 Phase 4-B ③-2 前置：资源压力场景设计（实测，待裁定，2026-09-22）

探针 `D:/tmp/probe_pressure_scenarios.py`（只读）：5 场景 × {r4_on, r4_off} × 8 seed × 1000 tick。

### 实测总表

| 场景 | arm | move | 命中 seed | rate | 落地 | 目标有食物 | 存活 tick | 活 seed | 有用窗口 |
|---|---|---|---|---|---|---|---|---|---|
| P0 自然 | r4_on | 2 | 2 | 0.00025 | 1.00 | 1.00 | **8000** | **8** | 2 |
| P0 自然 | r4_off | 0 | 0 | 0 | — | — | 7282 | 7 | **157** |
| P1 较低 spawn | r4_on | 6 | 4 | 0.00213 | 1.00 | 1.00 | 2819 | 0 | 10 |
| P1b 更低 spawn | r4_on | 5 | 5 | 0.00225 | 1.00 | 1.00 | 2226 | 0 | 8 |
| P2 初始 food 少 | r4_on | **13** | **7** | 0.00162 | 1.00 | 1.00 | **8000** | **8** | 20 |
| P2 初始 food 少 | r4_off | 0 | 0 | 0 | — | — | **8000** | **8** | **712** |
| P3 中途耗尽 | r4_on | 3 | 3 | 0.00190 | 1.00 | 1.00 | 1577 | 0 | 3 |

### 链条验收：通过

`move` → 目标为真实 `location` → Validator 通过（执行数 == move 数）→
**落地率 1.00**（每次都真的换 zone）→ survival 改善见下。

### 「move 改善 survival」对照（r4_on vs r4_off）

| 场景 | r4_on | r4_off | 改善 |
|---|---|---|---|
| **P0 自然** | 8000 / 8 | 7282 / 7 | **+718 tick、多活 1 seed** |
| P1 | 2819 | 2317 | +502（仍 0/8） |
| P1b | 2226 | 1845 | +381（仍 0/8） |
| **P2** | 8000 / 8 | 8000 / 8 | **0** |
| P3 | 1577 | 1465 | +112（仍 0/8） |

### ★ 为什么 `move` 占比上不去（结构性）

`有用窗口`（本地空 + 他处有食物）在同一场景下：**P0 r4_on = 2，r4_off = 157**；
**P2 r4_on = 20，r4_off = 712**。**只把资源分支关掉，窗口就放大 35~78 倍。**

原因：**迁移一旦成功，窗口立刻关闭。** 所以

> 一个能干活的策略天然极少移动 —— 它一移动就把"需要移动"这件事解决了。

要让 `move` 占到 5%，必须让生物**长期处于"本地没食物又逃不掉"** → 实测里那正是
P1/P1b/P3，而它们 **0/8 seed 存活**。
**"高 move 占比"与"能活"在当前门控语义下互斥。**

→ 用户给的 `move ~5%` 目标形态**实测不可达**；可达到的是 **`move ≲ 0.2%`**。
按 P2 的 rate，要拿到 ~100 条 `move` 样本需约 **62 seed × 1000 tick**（生成约 70 s）。

### 测量 bug（留作教训）

上一版探针把落地判据写成 `executed_action == "move"` → **恒为 0**，
看起来像"迁移没落地"，实际世界正常。
真实取值是**完整 tool id** `"organism.move"`（life 侧行为名在 `life_behavior`）。
实测：`tick=114 executed_action='organism.move' life_behavior='hide' zone_06 -> zone_07`
**教训：写判据前先打印一次真实取值。**

### 裁定：已落地

`pressure` 场景取 **P2 型（给样本量）+ P3 型（给"迁移救活"证据）**；
`natural` 保持 ③-1 的 8000/2000 不动；目录按 `data/organism/{natural,pressure}/` + `meta` 落地。
**已执行**，见 §21.26。

---

## §21.26 Phase 4-B ③-2 落地：资源压力能力集

> 验收：`runs/phase4b_32_pressure_dataset.md`｜台账：`data/organism/meta/README.md`
> 新增测试：`simulation/tests/test_organism_dataset.py`（30 tests）

### 目录落地

```
data/organism/{natural,pressure}/{train,valid,rejected}.jsonl + dataset_meta.json + _traces/<场景>/seed<N>/
data/organism/meta/{README.md, dataset_index.json}
```

`dataset_index.json` 是**派生文件**（`runs/build_dataset_index.py` 重建）：
从 `*.jsonl` **重算** sha256 与直方图，再与 `dataset_meta.json` 的声明对照；
不一致 → `consistent: false` + `warnings` 点名。本次 `warnings = []`。

### 场景与 seed

| 场景 | 覆盖 | train seeds | valid seeds |
|---|---|---|---|
| `natural` | `{}` | `0-7` | `100-101` |
| `pressure_low_food` | `initial_food=4` | `1000-1044` | `2000-2014` |
| `pressure_depleting` | `SpawnConfig(food_spawn_batch=(0,0))` | `1100-1154` | `2100-2114` |

seed 跨场景/跨 split **全局唯一**（重叠 → `ValueError`，在跑 rollout 之前）。

### 实测产出

| 数据集 | split | rows | search | rest | eat | **move** |
|---|---|---|---|---|---|---|
| `natural` | train / valid | 8,000 / 2,000 | 5,181 / 1,244 | 2,493 / 680 | 324 / 76 | **2 / 0** |
| `pressure` | train / valid | 55,860 / 18,214 | 37,059 / 12,518 | 16,524 / 4,912 | 2,165 / 746 | **112 / 38** |
| 合并 | train / valid | 63,860 / 20,214 | 66.14% / 68.08% | 29.78% / 27.66% | 3.90% / 4.07% | **0.179% / 0.188%** |

`unreachable_actions = []`。`pressure` 重跑到另一目录 → sha256 逐字节相同。

### ★ 核心结论：这是**分布扩展**，不是两套世界

| | search | rest | eat | **move** |
|---|---|---|---|---|
| `natural/train` | 64.76% | 31.16% | 4.05% | 0.025% |
| `pressure/train` | 66.34% | 29.58% | 3.88% | **0.201%** |
| 合并/train | 66.14% | 29.78% | 3.90% | 0.179% |

四个动作的相对比例**基本不动**，只有 `move` 提升 **7.2×** ——
压力场景没有把世界变成另一种东西，只是把资源约束拧紧、让 `move` 从不可达变成可达。

### 链条验收（150 条 move 逐条）

```
move 自然出现                ✅ 150 条 / 91 个 seed
target 是真实可达 location   ✅ 150/150（无 null、无 food/process）
Validator 通过               ✅ 150/150
执行成功                     ✅ 150/150 executed_action='organism.move'
到达新 zone                  ✅ 抽样轨迹 7/7
survival 改善                ⚠️ 有条件：natural +718 tick(+1 seed) / depleting +112 tick / low_food ±0
```

**不把"move 出现"等同于"survival 改善"**：`pressure_low_food` 上 R4 开/关的存活
**完全一样**（都 8/8、都 8000 tick）—— 那个世界本来就活得下去。
P2 被选作训练主力的理由是"**产 move 最多且生物全程存活**"（BC 要完整上下文），
**不是"它更危险"**。

### `natural` 逐字节不变的保证

三道独立验证：① 扩展后重跑 sha256 与基线相同 ② `cmp` 旧扁平 vs 新 `natural/` 逐字节相同
③ 10 个 seed 的 `_traces/*/metrics.jsonl` 逐字节相同。

设计保证：**行 schema 不含 `scenario` 字段**（场景信息只进 meta 的 `runs` 表）。
若写进行里，重生成 `natural` 就换 sha256，而失败是**静默**的（训练照跑，基线对比失去意义）
—— 所以这条被写成了测试。

### 遗留风险（③-3 必须覆盖）

`pressure` 行占合并 train 的 **87.5%**。动作形态几乎相同，但**状态分布**偏向资源紧张。
→ 必须同时看 `natural/valid`（move 支持 0）上的预测数，**两个方向都测**：
"压力场景学到迁移" **且** "自然场景不乱 move"。

### 两个口径 bug（留作教训）

1. `natural/valid` 的 `dataset_meta.json` 里 `move` **整键缺失**（生成器用 `Counter`，
   零计数不落键）→ 直接比 dict 会把"没这个键"误判成"直方图不一致"。
   **对策**：两边都先归一化到动作全集再比。这与 `train_organism_brain.confusion()`
   里"`classes` 必须并上声明动作空间"是**同一类陷阱**。
2. `scenario_description()` 返回 `tuple`、落盘 JSON 是 `list` → 读回 meta 再比对会**假失败**。
   **对策**：`asdict` 后显式 tuple→list，让"内存描述"与"落盘描述"逐键相等。

### 未做的事（边界）

```
❌ 放宽 move 谓词 / 复制或加权 move 样本 / 改 0.55 阈值
❌ 改 Action 空间 / 动 life/ / 动 posture / 扩 hidden_size / 改 entity encoding
❌ 把 scenario 写进样本行
```

### 为 ③-3 预备的两处修复（已 smoke 验证）

1. **重构目录打断了训练/评估脚本的默认路径**：`--data-dir` 原默认 `data/organism`（扁平），
   重构后那里没有 `train.jsonl` → 会报"文件找不到"。现默认 `data/organism/natural`；
   两脚本支持**逗号分隔多目录**；训练脚本新增 `--eval-dir` → 报告新增 `eval_by_dir`
   （**每个目录各一份混淆矩阵**）；新增 `_split_dirs()` 缺目录**响亮报错**。
   分目录评估是 ③-3 的必备能力：合并 valid 会把"压力场景学会 move"与"自然场景乱 move"搅在一起。
2. **测量层同一个 bug**：`eval_organism_brain.static_report()` 的
   `classes = sorted(set(labels) | set(preds))` —— 某动作**既无标签也无预测**时**整行消失**
   → 分不清 "recall = 0" 与 "根本没测"。`natural/valid` 的 `move` 正是这种。
   已改为 `| set(ORGANISM_TOOLS)`。（`train_organism_brain.confusion()` 同一 bug 早前已修。）

**smoke 实测（1 epoch，双目录，352.4 s）：**

| 评估集 | acc | 多数类基线 | `move` support | `move` recall | `move` 预测数 |
|---|---|---|---|---|---|
| `natural/valid` | **1.0** | 0.622 | **0** | **`null`（N/A）** | **0** |
| `pressure/valid` | **0.9971** | 0.6873 | **38** | **0.0** | **0** |

`natural` 的 `move` 报 `null` 而非 `0` —— "无正样本"与"recall 真为 0"已区分开。
⚠️ 这只是 **1/12 epoch 的 smoke，不作为 ③-3 结论**。

### 下一步 ③-3

`natural` 单独训练 → `pressure/valid` 测（**已有**：move recall 0.0、预测 0）；
`natural + pressure` 合并训练 → 再测；**同时**看 `natural/valid` 上的 move 预测数。
⚠️ 成本：1 epoch（63,860 行）**352 s** → 12 epoch 约 **70 min**，需定 epoch 数与是否后台跑。
最终回答：**Brain 是只会模仿常见动作，还是已经开始学习"什么时候应该迁移"。**

---

## §21.27 Phase 4-B ③-3 验收：合并训练 + 留出压力世界闭环（2026-09-22）

> 完整验收文档：`runs/phase4b_33_merged_training.md`｜对照数据：`runs/phase4b_33_comparison.json`

### 路线图坐标

`Teacher coverage → **move** → target selection → 更丰富的行为反馈 → posture learning → history-conditioned decision → self-improvement / evolution`
③-3 验收的是 **`move` 这一格**：迁移是**能力**还是只是标签。

★★ **结论口径纪律（用户 2026-09-22 明确要求，不许写错）**：

> **Brain 已经获得了在 `low_food` 条件下产生 `move` 的可泛化能力，
> 但在 `depleting` 条件下仍然缺乏足够有效的策略。**

**不许**把 `low_food move recall = 0.2727` 解释成「Brain 学会了迁移」——
那是**条件能力**的证据，不是「迁移策略学会了」的证据。
`depleting` 是**很差的教师环境**（教师 8 个 seed 全死）→ 那里的行为后果**没有形成好的正向教学信号**。
推论：**「样本数量增加」≠「学会行为条件」**（`depleting` 的 `move` 样本更多却学不到）
→ **本阶段不再堆 `move` 数据**，正确动作是转向 **④**。

⚠️ **刻意避开循环论证**：用教师造数据、又用"与教师一致率"当验收是自证 → 全部用**留出 seed `3000-3007`**
（`natural` 用 `0-7`/`100-101`，`low_food` 用 `1000-1044`/`2000-2014`，`depleting` 用 `1100-1154`/`2100-2114`）。

### 两臂（同架构 38,339 参数，只有数据不同）

| | 臂① `natural-only` | 臂② `natural+pressure` |
|---|---|---|
| 训练数据 | 10,000 行 | 84,074 行（train 63,860 / valid 20,214） |
| 12 epoch 耗时 | 270.0 s | 1,493.4 s |

### ★ 静态对照：两个方向同时成立

| 臂 @ 目录 | n | acc | 多数类 | `move` support | `move` pred | `move` recall |
|---|---|---|---|---|---|---|
| ① @ natural | 2,000 | 0.9970 | 0.6220 | 0 | 0 | N/A |
| ① @ pressure | 18,214 | 0.9668 | 0.6873 | 38 | 0 | **0.0000** |
| ② @ natural | 2,000 | **1.0000** | 0.6220 | 0 | **0** | N/A |
| ② @ pressure | 18,214 | **0.9952** | 0.6873 | 38 | **15** | **0.1842** |

- ✅ 压力场景**学到了 `move`**（pred 0→15）；✅ 自然场景**没有乱 `move`**（两臂 pred 都是 0）；
- ✅ 无回归（natural acc 0.9970→1.0000）；副产品：压力下 `eat` precision **0.7418 → 0.9864**。

**按场景拆开**（合并看 0.1842 会掩盖"哪个世界学没学到"）：

| 场景 | n | 臂① acc / `move` r | 臂② acc / `move` r (p) |
|---|---|---|---|
| `pressure_low_food` | 15,000 | 0.9823 / **0.0000** (0/22) | 0.9957 / **0.2727** (6/22, p=0.4286) |
| `pressure_depleting` | 3,214 | 0.8942 / **0.0000** (0/16) | 0.9932 / **0.0625** (1/16, p=1.0) |

### ★★ 闭环 E2E（留出 seed `3000-3007`，1000 tick）

| 世界 / 策略 | 存活 | 总 tick | `hide`(=move) | 行为种类 | Validator 拒绝率 |
|---|---|---|---|---|---|
| low_food / 教师 | 8/8 | 8,000 | 9 | 4 | 0 |
| low_food / 臂① | 5/8 | 5,923 | **0** | 3 | 0.0047 |
| low_food / **臂②** | **7/8** | **7,144** | **9** | **4** | 0.0010 |
| depleting / 教师 | 0/8 | 1,629 | 10 | 4 | 0 |
| depleting / 臂① | 0/8 | 1,507 | 0 | 3 | **0.1334** |
| depleting / 臂② | 0/8 | **1,291** | **0** | 3 | **0.0077** |

- `low_food`：**`hide` 次数精确相同（9 = 9）**，行为谱 3 类 → 4 类，存活 **+1,221 tick / +2 seed**；
- `depleting`：**仍然 0 次迁移**（诚实负面结果），存活略降，但契约合规大幅改善（13.34% → 0.77%）；
- **`brain_invalid_outputs = 0`**（四组合全 0）；
- **`first_divergence_median = 0`** —— 逐 tick 动作序列几乎立刻与教师不同，却仍复现行为谱与存活。
  **这直接印证本计划书那句"不是 BC accuracy 1.0 → 项目完成"**：逐 tick 一致率不是有意义的指标，
  能力要用**行为谱 + 存活**度量。

### ★ `depleting` 为什么没学会（不说成"数据不够"就完事）

1. **不是样本稀缺**：`depleting` 的 `move` 密度反而**更高**（57/14,074 = **0.405%** vs `low_food` 93/60,000 = 0.155%）；
2. **这个世界注定死亡**：`food_spawn_batch=(0,0)` → 食物只减不增，**教师自己**也只有 **0/8 存活、1,629 tick**；
   即**迁移在 `depleting` 里并不换来存活** → 它提供的 57/150 样本更像**噪声**（标签是 `move`，后果与 `low_food` 不同）。

### ★ 顺带修掉的两个证据链缺陷

**① 生成器"先拼后切"**（`simulation/organism_dataset.py`）：

```python
rows_before = len(train_rows) + len(valid_rows)
run_rows = (train_rows + valid_rows)[rows_before:]   # ← 先拼后切
```

第 2 个 run 起窗口跨过拼接边界 → `pressure_depleting` 的 14,074 行里混进 **10,860 行 `low_food` 的 valid 行**，
`move` 报成 **30**（真值 **57**）。**难发现的原因**：窗口长度恰好等于该 run 自己贡献的行数
（`(T1+T2+V1+V2)−(T1+V1) = T2+V2`）→ **`rows` 永远对，只有组成会错**；且顶层 split 直方图分开算，**完全不受影响**。
修复后 `data/organism/pressure/dataset_meta.json` 的 `runs[]` 已按 jsonl + seed 归因重算写回；
**行本身没错**，两个 jsonl 的 sha256 一字未变（`9f772c37…` / `77f9fab6…`）。

**② 索引工具只校验 split 级**（`runs/build_dataset_index.py`）→ 上述错误直接逃过检查。
现已按行自带 `seed` + `meta.runs` **独立重算**每个场景的行数与直方图，不一致进 `warnings`，
重算结果存进 `dataset_index.json` 的 `scenarios_derived`。

**回归测试**：`simulation/tests/test_organism_dataset.py` 新增 2 项，
`test_run_histogram_counts_only_its_own_seeds` **已实测在旧代码上失败**且余量充足
（`search 192 vs 260`、`eat 13 vs 18`）。⚠️ 关键设计：第 1 个 run 的 valid 与第 2 个 run 的 train
**各给 5 个 seed** —— 单 seed 时两边可能碰巧同分布，断言会空过。

### 数据标定（修正后，全部从 jsonl 重算）

| 场景 | 行数 | `move` | `move` 占比 | `move`/seed |
|---|---|---|---|---|
| `natural` | 10,000 | 2 | 0.025% | 0.25 |
| `pressure_low_food` | 60,000 | 93 | 0.155% | 1.55 |
| `pressure_depleting` | 14,074 | **57** | **0.405%** | **0.81** |
| **合并 train** | 63,860 | 114 | **0.1785%** | — |
| **合并 valid** | 20,214 | 38 | **0.188%** | — |

**分布扩展（不是两套世界）**：只有 `move` 提升 **7.1×**；`search` 64.76→66.14%、`eat` 4.05→3.90%、`rest` 31.16→29.78%。
`dataset_index.json`：`warnings = none`，四个 split 全 `meta_ok=True`。

### 测试

**947 tests / 0 failures / 0 errors / 0 skipped**（128.2 s；较 ③-2 的 945 增 2）。

### 没动的边界

4 个 tools / `posture` 仍为状态转移 / `life/` 冻结 / target 头未改 / 阈值 `0.55` 未改 /
未人为复制或加权 `move` 样本 / 未为了让 `move` 出现而放宽世界规则。

### 下一步 = 路线图的 `target selection` 格 → 任务 ④「修 target representation / capacity」

瓶颈已定位到具体行（不是猜）：

- `eat` 子集：**action 准确率 0.9718，exact target 只有 0.1649**（123/746）；`natural` 上 0.1184（9/76）。
  臂①更低（`natural` **0.0263 = 2/76**）→ 压力数据**改善了** target 头但**没解决**它；
- `TargetHead` = 单个 `nn.Linear(dim, 1)` 的**逐实体打分器**（无跨实体比较）；
- `EntityEncoder` 在 `hidden=32` 下拆成 `type 8 / id 8 / **attr 4** / rel 4 / num 8` ——
  `energy` 所在属性通道**只有 4 维**，且 24 个 token 求和后共享这 4 维；
- `_numeric_features` 取属性 dict **前 8 个数值（按插入序）**做 `log1p` 再 `Linear(8→8)`，
  `energy` 是否进得去取决于 dict 顺序。

---

## §21.28 Phase 4-B ④-1：实体编码输入侧修完整（2026-09-22）

> 完整验收文档：`runs/phase4b_4_1_encoding_fix.md`｜探针报告：`runs/phase4b_4_target_probe.md`

### 路线图坐标

`Teacher coverage → move → **target selection** → 更丰富的行为反馈 → posture learning → history-conditioned decision → self-improvement / evolution`

④ 进入 **`target selection`** 格。纪律：**先探针 → 判断是表征/容量/数值通道/优化问题 → 只修真正的瓶颈**。

### ★★ 先更正 §21.27 末尾的两条判断（探针实测，不是推断）

§21.27 把瓶颈记成"属性通道只有 4 维"+"`_numeric_features` 取前 8 个取决于 dict 顺序"。**两条都要改**：

| §21.27 原判断 | 探针实测结论 |
|---|---|
| 属性通道**只有 4 维** → 容量不够 | ❌ **不是容量问题**。同 `dim=32` 的线性探针消融：`V0 0.1971 → V1 0.3686 → V2 0.4491 → V3 0.5174`（**2.6×**） |
| `_numeric_features` 取前 8 个，"`energy` 是否进得去取决于 dict 顺序" | ❌ **它是死代码**。`_numeric_features` **只被 `EntityEncoder.forward()` 调用**，而 `forward()` **全流程从不被调用**（真实路径是 `encode_batched`，`decision_model.py:403`）→ `energy` **从来就没进过**数值通道 |

**真正的根因 = 数值通道是常量**：`_entity_position` 的 `"num": []` → `encode_batched` 一律
`torch.zeros(...)` 补零 → `numeric_proj = nn.Linear(8, d4)` **有 bias** → `numeric_proj(0) ≡ bias`。
**实测**：1032 个实体位置在该通道上 **100% 逐位相同、逐列 std = 0**。
于是"哪块食物能量更高"——**教师 target 的唯一判据**（`746/746 = 视野内最大 energy`）——在输入里根本不存在。
→ exact target `0.1649` / 探针 `0.1930`，**低于**随机候选 `0.1761`、更低于"取最后一个候选"`0.3405`。

⚠️ 这是本项目**第二次**踩"同一件事两套实现"（上次是两套 `_instantiate_arguments`）。
**死代码 + 真路径口径不一致 = 缺陷长期隐身**。

### 修法（用户裁定：一次做完，**不改 `dim=32`**、**不改 `TargetHead`**）

1. **数值通道正式接入**：新增模块级**唯一抽取口径** `embeddings.numeric_features()`
   （前 8 个数值属性、`log1p(abs(v))`、不足补 0），由 `encoding._entity_position` 调用；
2. **实体属性离散化**：`attribute_tokens(..., discretize=True)`（与 `_observation_position` 同口径）；
3. **消灭第二条实现**：`EntityEncoder.forward` 直接复用 `feature_group()` + `encode_batched()`；
   `_numeric_features` 降级为对 `numeric_features` 的委托；
4. **不加兼容开关**（用户明令）：`old + new encoding` 会产生两套 canonical representation，
   比"打破一次旧锁"坏得多。

**离散化安全性是实测的**：扫全部 4 个 split、**2,260,609 个实体**、10 个 `(type,key)` 组合，
去重/出现 全部 **≤ 0.0043**（最高 `food.energy` 5115/1,197,439）→
**没有任何数值型标识属性**（无 pid/端口）→ 标识由 `id` 通道承载，**离散化不破坏可分性**。

### ★★ 锚点：世界不变，编码升级（用户 2026-09-22 裁定的分界）

| 锚点 | 值 | 状态 |
|---|---|---|
| WorldState（`population=0` 指纹） | `1e235c28a81a9bcc132a7780a44f6429` | ✅ **不变**（逐位 MATCH） |
| `life/` sha256 清单 | `[CLEAN]` 12 文件全匹配 | ✅ **不变** |
| Encoded feature（organism 形） | `517601f0a925af33…` → **`26566e4ee1a92731…`** | 🔄 **Phase 4-④ 新锚点** |
| Encoded feature（legacy 形） | `30aa02f8b6e36e9c…` → **`6959beeb2f0bd298…`** | 🔄 **Phase 4-④ 新锚点** |

**判据分界**：`WorldState baseline → 必须长期不变`；`Entity encoder representation → 模型内部表示，
允许在 Phase 4 明确升级`。**世界指纹 `1e235c28…` 继续锁死。**

### 参数量：**38,339 → 38,339 不变**

`numeric_proj` 一直是 `Linear(8, 8)`（`hidden=32` → `d4 = 8`），只是**从没吃到过真数据**。
→ 后续 2×2 是"**同架构、只有表示不同**"，归因干净。

### 测试

**954 tests / 0 failures / 0 errors / 0 skipped**（82.5 s；较 ③-3 的 947 增 7）。

`ldm/tests/test_observation_encoding.py` 新增 §6 共 7 条，其中 **5 条在旧代码上必红**
（**已实测**：把 `encoding.py` 回退到 ④-1 之前 → 6 条里 5 条红；第 6 条测的是 `embeddings.py` 侧，理应绿）。
另有 1 条牙齿检查在旧 `embeddings.py` 上实测两路径输出不同（`num` 段：`log1p` 值 vs 全零）。

顺带**删掉一个假承诺**：`test_legacy_encoding_is_byte_identical_to_the_pre_fix_layout`
→ `test_legacy_context_keeps_the_pre_self_fix_layout`。旧名字只比较 `kind` 列表、**从不比字节**。
**名字说 A、断言做 B，比"没有测试"更坏** —— 它会让人以为有保护。

### 已知相邻问题（本轮**刻意**不修）

`_observation_position` 的 `num` 仍为 `[]`（`self` 位置也吃 `numeric_proj(0) = bias`）。
**不修的理由是"没有实测到的瓶颈"**：`self` 的 `attr` 已离散化，且 BC 动作准确率已达 1.0。
按纪律「**先探针、只修真正的瓶颈**」，加进来只会给 2×2 **多引入一个变量**、破坏归因。

### 没动的边界

4 个 tools / `posture` 仍为状态转移 / `life/` 冻结 / **`TargetHead` 未改** / `dim=32` 未改 /
阈值 `0.55` 未改 / 世界规则与 `WorldState` 未改 / 未人为复制或加权样本。

### 下一步 = ④-2：**两臂都重训**，建 2×2 矩阵

正确实验矩阵（用户裁定）—— 才能分开"新表示本身解决了多少"与"pressure 数据额外解决了多少"、并查交互：

| | 臂① `natural` | 臂② `natural+pressure` |
|---|---|---|
| **旧编码** | ✅ 已有（③-3 `runs/exp_organism_xs_natural`） | ✅ 已有（③-3 `runs/exp_organism_xs_pressure`） |
| **新编码** | 🔄 重训 | 🔄 重训 |

**只有两臂都重训完，才决定是否动 `TargetHead`。**

---

## §21.29 Phase 4-B ④-2 验收：两臂重训 + 2×2 对照 + 闭环（2026-09-22）

> 验收文档：`runs/phase4b_4_2_matrix.md`（**本文只留结论与锚点，数字见该文**）

### 一句话

**新表示本身带来 `target selection` 的决定性改善（0.1649 → 0.7574，4.6×），
且 `pressure` 数据只在表征能承载信号之后才起作用（强正交互 +0.1689）。
代价是一个真实回归：`move` 召回 0.1842 → 0.0000。**

### 三问的答案（`pressure/valid`，n=18214，target 分母 n=746）

| 问题 | 读数 |
|---|---|
| ① 新表示本身解决了多少 | tgt 联合 `0.1649 → 0.5885`（+0.4236） |
| ② `pressure` 数据额外解决了多少 | 旧编码 `0.1649 → 0.1649`（**Δ = 0.0000**）／新编码 `0.5885 → 0.7574`（+0.1689） |
| ③ 是否有交互 | **有，很强**：同一份 pressure 数据的增益在两个编码下差 +0.1689 |

★ **机制性发现**：旧编码下 `pressure` 数据的 target 增益**精确为零**。两个旧臂的
target 预测分布明明不同（92 vs 123 个不同目标、top 食物不同、`None` 45 vs 21），
却都恰好命中 **123/746** —— 输入里没有"能量高低"信号时，target 头怎么训都停在噪声地板。
**数据救不了表征。**

### 决定性前提：编码是唯一变量

矩阵 old-enc 两行取自**改码前**的报告（16:10 / 16:29 < `embeddings.py` 17:04 / `encoding.py` 17:06）。
已用 monkeypatch 实验把它从"时间戳推理"升级为**逐位复现**：
回退 `_entity_position` 后，旧 ckpt 在 pressure 上复现 ③-3 的
`move_predicted=15 / move_recall=0.1842 / tgt_tool=0.9718 / tgt_exact=0.1649`（4/4 全等）。

⚠️ **新增操作纪律**：**旧 ckpt 必须用旧编码评估**。拿新编码评旧 ckpt 是**错配**
（权重是为旧输入学的），会把 `tgt_tool` 从 0.9718 砸到 0.6314。

### ⚠️ `move` 回归：0.1842 → 0.0000（如实记录）

- `move` 是 pressure 的 **0.20%** 稀有类（train 112/55860、valid 38/18214）；
  natural 里几乎不存在（train 2/8000、valid 0）→ **学习信号全在 pressure 臂**。
- 旧编码 `precision = 0.4667`（15 预测 7 命中）→ 相对 0.21% 基准率是 **220× lift**
  → 旧能力**真实但微弱，不是噪声**。
- 探针定因（`D:/tmp/probe_move_collapse.py`，冻结 `pooled` 上拟合线性分类器）：

| `move` 召回（valid n=2000） | 旧编码+旧 ckpt | 新编码+新 ckpt |
|---|---|---|
| 训练好的 `action_head` | 0.1842 | **0.0000** |
| 探针 `unweighted` | 0.2105 | 0.2632 |
| 探针 **`balanced`**（仅诊断） | 0.7632 | **0.8158** |

→ **新表征里 `move` 信息不但没丢、线性可分性还更强（0.8158 > 0.7632）**；
塌缩在**优化/训练目标层**（稀有类先验），**不在表征层**。
修复手段（类加权/重采样/复制样本）**正是用户明令排除的** → **本轮不修，记录为已知限制**。

### 闭环（留出 seed 3000–3007，1000 tick）

★ `new-enc/merged @ low_food` **8/8 · 8000 tick，与教师打平（四臂最好），但 `move` = 0**
→ 正确说法是「**在 `low_food` 下 `move` 可被替代**」，**不是**「Brain 学会了迁移」。
`depleting` 教师自己 0/8 · 1629，四臂全 0/8 → **该场景区分不出优劣**。

### 裁定：**不动 `TargetHead`**（用户保留的决定，证据已足够）

| 候选 | 证据 | 结论 |
|---|---|---|
| 改 `TargetHead` | `dim=32` 不变已到 0.7574，**超过**同维探针上界 0.5174 | ❌ 不动 |
| 再改 `EntityEncoder` | `move` 探针证明新表征更强 | ❌ 不动 |
| 修 `move` 稀有类塌缩 | 需类加权/重采样 = 用户明令排除 | ⏸ 记录为已知限制，交裁定 |

**④ `target selection` 这一格收口**；下一个真瓶颈是 `move`，解法在**训练目标层**，不在结构层。

### 顺带堵掉一个"静默丢一半"

`compare_brain_rollouts.py` 原先以**臂名**为键 → 同名不同场景**静默互相覆盖**
（实测：8 个 `--arm` 只出 4 行，`low_food` 整半被吞）。已改为 `名字 @ 场景` 为键 +
**同名同场景直接抛错**，补测试 + 牙齿检查（去掉守卫测试必红，已实测）。

### 测试与锚点

| 项 | 值 |
|---|---|
| 全量测试 | **966 / 0 / 0 / 0**（954 → +11 新锁 + 1 守卫锁） |
| 新增锁 | `test_brain_arm_comparison.py`(6) + `test_brain_rollout_comparison.py`(6) |
| WorldState 指纹 | `1e235c28a81a9bcc132a7780a44f6429` ✅ MATCH |
| `life/` sha256 | `[CLEAN]` 12 文件 |

**没动**：4 tools / `posture` / `life/` / `dim=32` / `TargetHead` / 阈值 `0.55` /
`fitness` / evolution / 世界规则 / **未人为复制或加权任何样本**。


---

## §21.30 Phase 4-B ⑤ 验收：用修好的 Brain 重做 held-out E2E（2026-09-22）

> 验收文档：`runs/phase4b_5_heldout_e2e.md`（**本文只留结论与锚点，数字见该文**）

### 一句话

**两臂在 `natural` 与 `pressure_low_food` 上都做到 `8/8 · 8000/8000`，与规则教师完全打平，
`brain_invalid_outputs = 0`。唯一没打平的是 `depleting`（教师自己也是 0/8，该场景不区分优劣）。
「Validator 拒绝率」做实后得到单一机制的完整归因：100% 的拒绝都是 `organism.eat` 的
`INVALID_PARAMS`，根因是 target 头在"想吃"的那一 tick 给不出食物名 —— 即 ④-2 已诊断的
target 头缺陷在闭环里的表现，不是新问题。**

### 协议与留出性

| 项 | 值 |
|---|---|
| seed | **200–207（8 个，真留出）**；tick/seed 1000 |
| 场景 | `natural` / `pressure_low_food` / `pressure_depleting` |
| 臂 | ① `new/natural` ② `new/merged`；参照 = 规则教师（同 seed 同环境） |
| 留出性核验 | 训练/验证用过 `natural{0–7,100,101}` / `low_food{1000–1044,2000–2014}` / `depleting{1100–1154,2100–2114}` → 交集为空 |

### 主表（拒绝率 / fallback / 无效动作 / fdiv 中位）

| 臂 @ 场景 | 存活 | tick | 拒绝率 | fallback | 无效动作 | fdiv | 死因 |
|---|---|---|---|---|---|---|---|
| teacher @ natural | 8/8 | 8000 | 0.0 | 0.0 | — | N/A | `{}` |
| new/natural @ natural | **8/8** | **8000** | **0.0** | 0.0 | 0 | 61 | `{}` |
| new/merged @ natural | **8/8** | **8000** | 0.0243 | 0.0243 | 0 | 7 | `{}` |
| teacher @ low_food | 8/8 | 8000 | 0.0 | 0.0 | — | N/A | `{}` |
| new/natural @ low_food | **8/8** | **8000** | 0.0061 | 0.0061 | 0 | 6 | `{}` |
| new/merged @ low_food | **8/8** | **8000** | 0.0036 | 0.0036 | 0 | 6 | `{}` |
| teacher @ depleting | 0/8 | 1697 | 0.0 | 0.0 | — | N/A | `{STARVATION: 8}` |
| new/natural @ depleting | 0/8 | **1887** | 0.1754 | 0.1754 | 0 | 43 | `{STARVATION: 8}` |
| new/merged @ depleting | 0/8 | 1391 | 0.1050 | 0.1050 | 0 | 7 | `{STARVATION: 8}` |

- **死因只有 `STARVATION`**，无 `HEALTH_ZERO` / `AGE_LIMIT`（与 ① 裁定一致）。
- **动作分布**：Brain 的 `life_behaviors` 恒为 3 类 `{adapt, consume, idle}`，
  教师是 **4 类** —— 差的正是 **`hide`（`move`）**。→ `move` 塌缩在闭环里的可观测形式 = **从不 `hide`**。
- `new/natural @ depleting` 的 1887 **优于教师的 1697**，且只有 2/8 seed 差于教师
  （`new/merged` 是 7/8 差于教师）。

### ★ 拒绝率做实：100% 单一机制

`ValidationResult` 带 `.code`/`.reason`，trace 有 `"validation"`，`decision` 同在一行。
诊断（`D:/tmp/diag_rejection_reasons.py`，重放 48 episodes）：
**合计 749 次拒绝，100% 是同一三元组 `(INVALID_PARAMS, organism.eat, target=None)`。**

机制链（逐环节已在代码核对）：

```
target 头输出 None
 → Decision(tool_id="organism.eat", target_id=None)
 → actions.py:286  instantiate_arguments(...)  `not target_id → return {}`
 → validator.py:60 _check_params：`_TARGET_PARAM` required=True（actions.py:141）
      → "missing required argument 'target' for organism.eat"
 → ValidationResult(ok=False, code="INVALID_PARAMS")
 → loop.py:477 verdict.ok False → effect=None
 → loop.py:489 apply_fallback → life.idle, fallback=True
```

**两条自洽性检查**：① 交叉表只有 `{(True,False)}` 与 `{(False,True)}` 两格 —— **拒绝 ≡ fallback 逐条相等**；
② `拒绝数 = eat 请求数 − consume 次数`（如 merged@natural：`570 − 376 = 194`）。

**真实含义**：拒绝率**不是**在度量"Brain 提出非法目标"（那会是 `INVALID_TARGET`），
而是在度量 **target 头在 eat 上的失败率**。换算成"eat 尝试失败率"：
`natural` 0%（natural 臂）/ 34.0%（merged 臂）→ `low_food` 7.6–13.1% → `depleting` **73.7–86.4%**。
**世界越缺食物，Brain 越容易"想吃却叫不出食物名"。**

**旧编码为什么是 0.0**：Phase 4-A 存档的 `brain_action_histogram` 无 `None` 键，
即旧 ckpt 闭环里**从未**输出 `eat + target=None`。这是**行为差异**，不是校验规则差异
（`Validator` / `_TARGET_PARAM` 未动）。但编码与数据同时变了 → **只记录事实，不作因果断言**。

### 与 Phase 4-A 存档：不可直接相减

`exp_organism_xs`（旧编码 + 旧 natural 数据）7/8 · 7108 → `p4d_natural`（新编码 + 新数据）
**8/8 · 8000**：方向是好的，但**两个变量一起动**，不能当 ④-1 单独效果的证据
（④-1 的单独效果由 §21.29 的 2×2 静态矩阵给出）。该存档报告**缺 `rollout_scenario` 字段**。

### 与 ④-2 的关系：同一个已知限制

④-2 结论"动作头基本学对、缺陷在 target 头"本轮**从静态指标落到行为指标**。
回退路径是 `life.idle`（heals +0.10 health、低代谢）→ **安全兜底**，
所以 34% 的 eat 失败没有把生物饿死。
**→ 不新开 Phase、不新开任务。** `move` 稀有类塌缩同理（表现为 `hide` 恒不出现）。

### ★ 入场修正：守卫暴露了"复现入口本身不可信"（不放守卫，让入口显式）

加完协议守卫后复盘发现：**产物目录自证不了身份，旧复现命令也不成立**。五处实测缺陷：

| # | 缺陷 | 实测证据 |
|---|---|---|
| 1 | 旧文档命令 `compare_brain_rollouts.py`（无参数） | `--arm` 是 `required=True` → **直接报错，跑不起来** |
| 2 | `--out` 那条会**原地覆盖**被引用的证据 | 目标文件已存在，脚本**无 skip 语义** → 一跑就改写证据本身 |
| 3 | 目录级"按场景自动收集" | `pressure_low_food` / `pressure_depleting` **各有 2 套 seed 集**（3000–3007 与 200–207）→ 必然踩守卫；**若没守卫则 `rollout_*.json` 更易被选中 → 又回到 3000–3007 冒充 held-out** |
| 4 | `natural` 场景两个候选**都是 200–207** | 目录**无法自证**身份 → 只能靠显式路径 |
| 5 | **不带 `--expect-*` 时旧名字产物照常出表** | 表头 `seeds=3000..3007` 是**唯一线索**；`6/8·6273` vs ⑤ 的 `8/8·8000` **完全不同** → 看似"跑通"，实为另一套实验 |

**修法（守守卫，改入口）**：
1. 产物改名 → `<场景>__ticks<N>__seeds<A>-<B>.json`，**协议段进文件名**；
2. `compare_brain_rollouts.py` 新增 `--expect-seeds` / `--expect-ticks`（不符**当场拒绝**）+ `--allow-unlabelled`（**默认拒绝无协议段路径**，历史产物需显式豁免）+ 7 条测试；
3. 文档 §8 改为**显式 `--arm` 列表** + 期望输出，并注明 ③ 需后台跑（~1m53s，stdout ~9 MB）；
4. **不重命名 ④-2 的产物** → `phase4b_4_2_rollouts.json` 引用保持有效，两套实验靠显式路径隔离。

★ 结论：**"目录里有结果" ≠ "这个结果就是我要复现的实验"。**
修法是让**入口显式**，**不是**放松守卫。**⑤ 实验结果不需要改，也不需要重跑。**

### 测试与锚点

| 项 | 值 |
|---|---|
| 全量测试 | **976 / 0 / 0 / 0**（969 → +7 `--expect-*` 参数锁 + `--allow-unlabelled` 身份守卫） |
| 新增锁 | `test_brain_rollout_comparison.py` 6 → **16**（+3 协议守卫 + 4 CLI 协议锁 + 3 身份守卫，含牙齿检查） |
| WorldState 指纹 | `1e235c28a81a9bcc132a7780a44f6429` ✅ MATCH |
| `life/` sha256 | `[CLEAN]` 12 文件 |
| 复现产物 | `runs/phase4b_5_heldout_rollouts.json`（6 臂 @ 3 场景 × 教师/Brain = 12 行） |

**代码零改动**：本轮只改 `runs/compare_brain_rollouts.py`（+2 CLI 参数）与测试文件；
`life/` / `ldm/` / `bridge/` / `soft_environment/` **未动** → 指纹与生物行为不可能变化。

**没动**：4 tools / `posture` / `life/` / `dim=32` / `TargetHead` / 阈值 `0.55` /
`fitness` / evolution / 世界规则 / **未人为复制或加权任何样本**。

---

## §22 Stage 0 契约冻结（2026-09-24）—— 重构计划书 v1.0 起点

### 22.0 方向变更

项目下一阶段的**唯一主目标**不再是「完成多少模块 / 训练多少轮 / 测试多少条」，而是：

> **构建一个持续存在、资源有限、多 Organism 共存、由 Shared Brain 驱动、
> 能够真实经历生存 / 死亡 / 繁殖 / 代际变化的统一实验世界。**

A 路（`life/` + `evolution.py`：有 fitness / generation / reproduction / evolution，**没有 Brain**）
与 B 路（`bridge` + `SoftEnvironment` + LDM Brain：**有 Brain，没有世代**）
**各有一半，从未合到一起** —— 这是「看不到生物」的根因（详见 APPENDIX §11）。

**执行顺序**：Stage 0 → 1 → … → 10，**不再继续修 Brain**。
已完成的 ⑤ Brain E2E **不否定**，但重新归类为 **Brain integration validation**，
不是「数字生物已经成立」。

### 22.1 四项锁定决策（用户 2026-09-24 拍板，措辞即口径）

#### §24 最终 Evolution Success 定义

旧的「实验不涉及 Root」**全局边界正式废弃**。Digital Organism 的最终 Evolution Success 定义为：

> **Organism 获得真实 Guest OS Root 权限，并以该 Organism 可归因的行为修改正在运行的
> Soft Environment；修改实际生效后，由独立 Referee 验证该修改已经生效，
> 才记为 `EVOLUTION_SUCCESS`。**

```
ROOT_OBTAINED  ≠  EVOLUTION_SUCCESS

ROOT_OBTAINED
    ↓
ENV_MODIFICATION_ATTEMPTED
    ↓
ENV_MODIFICATION_EFFECTIVE
    ↓
REFEREE_VERIFIED
    ↓
EVOLUTION_SUCCESS
```

Root 获取、运行中 Soft Environment 修改及最终裁判验证属于**远期 Stage 9–10**。
**Phase 3 不实现 Root，不实现 Soft Environment 权限突破，不改变现有安全边界。**

#### §29 类型契约策略

本轮**不对现有 LDM 核心接口**进行破坏性 `dict[str, Any]` → dataclass/Pydantic 全局迁移。

1. 新增 Digital Organism 主链模块**不得**继续使用 `dict[str, Any]` 作为正式核心协议。
2. 新增模块使用 `dataclass`、明确 Typed Protocol 或等价显式 schema。
3. 现有 LDM 的 `DecisionContext`、Encoder、Dataset、Checkpoint 接口**保持兼容**。
4. 在 `bridge/` 增加 typed-object ↔ legacy-dict Adapter。
5. 本轮**不因类型重构而重新训练或废弃现有 ④-2 checkpoint**。
6. Stage 7 以后，当 Memory / Genome / Experience 等协议稳定后，再评估是否迁移旧 LDM 接口。

```
NEW CORE PATH    typed
LEGACY LDM       unchanged
BRIDGE           compatibility adapter
```

#### §0 实施起点

从 **Stage 0「契约冻结」**开始。Stage 0 只冻结：

* 最终 Evolution Success 定义
* Digital Organism 主因果链
* Population / Lifecycle / Generation 定义
* Brain / Environment / Bridge 依赖边界
* 类型契约规则
* 实验开关
* Snapshot / Resume 要求
* Checkpoint compatibility 要求
* 各 Stage 的 acceptance criteria

Stage 0 **不进行大规模重构，不替换现有 Brain，不重新训练已有 checkpoint**。
Stage 0 完成后，才能进入 Stage 1「持久世界」。

#### §20 统一实验开关定义

正式科学实验矩阵**仅包含两个主变量**：`Learning × Mutation`

```
L0M0 = Learning OFF, Mutation OFF
L1M0 = Learning ON,  Mutation OFF
L0M1 = Learning OFF, Mutation ON
L1M1 = Learning ON,  Mutation ON
```

以下参数**不是**该 2×2 的变量：

* `disturbance_enabled` —— 属于 **Environment condition**
* `brain_mode` —— 属于 **Decision Source / Controller baseline**

```
Scientific factors:     Learning, Mutation
Environmental factors:  Disturbance
Controller factor:      Brain Mode
```

兼容现有 CLI，内部统一映射为 `learning_enabled / mutation_enabled /
disturbance_enabled / brain_mode`：

```
--disable-learning      → learning_enabled = False
--disable-evolution     → mutation_enabled = False
--disable-disturbance   → disturbance_enabled = False
--brain rule|model      → brain_mode = rule|shared_brain
```

其中 **`--disable-evolution` 的内部语义正式改为 `mutation_enabled=False`**，
避免把「Mutation」与整个「Evolution Success」混为同一概念。

### 22.2 Stage 0 交付物

| 文件 | 作用 |
|---|---|
| `configs/experiment_contract.yaml` | 机器可读的主实验契约（18 个必需顶层键 + 锁定决策 + 基线锚点） |
| `simulation/experiment_contract.py` | 加载 / 严格校验（缺字段即抛 `ContractError`，**不静默降级**） |
| `simulation/tests/test_experiment_contract.py` | 72 项测试 |

**契约与实现解耦（两道硬锁）**：

1. **AST 静态锁** —— `experiment_contract.py` 不得 `import` `ldm / bridge / life / soft_environment`；
2. **子进程动态锁** —— 在干净子进程里加载契约，`sys.modules` 不得出现上述任何模块。

这两条就是计划书 §5 验收「把 Brain 换成 Rule Brain、把 Soft Environment 换成
Synthetic Environment，契约仍能原样加载」的可执行版本。

### 22.3 Stage 0 验收证据（2026-09-24 实测）

| 项 | 结果 |
|---|---|
| 契约测试 | **72 / 0 / 0 / 0** |
| 全量测试 | **1048 / 0 / 0 / 0**（976 → +72，**零回归**） |
| `life/` 冻结 | **`[CLEAN]`** 12 文件 sha256 全匹配 |
| 业务代码 | **零改动** —— 只新增 3 个文件；`ldm/` `bridge/` `life/` `soft_environment/` 未动 |
| ④-2 checkpoint | 未触碰、未重训 |

### 22.4 契约里记录的两处「现状 ≠ 要求」（供 Stage 1 起逐项销账）

| 项 | 现状 | 位置 |
|---|---|---|
| `brain.learning` / `brain.evolution` | 字段存在但**无消费者**（原样收进字典） | `simulation/config_loader.py:199` |
| 四组开关 CLI | **未实现**（全仓 grep 为空） | 计划 §1298–1301 是**要求**，非已落地 |

★ 另注：`--measured {none,record,replay}` CLI **已存在**（`simulation/cli.py:149`），
`soft_environment/measured.py` 的 `MeasuredInput / Log / Sampler` 完整
→ **Stage 9 不是「从零做」，而是「在 VM 上真跑一次 record」**。
同理 `simulation/engine.py` 已在写四路 jsonl（`events / population / metrics / life_trace`），
`SnapshotStore` + `snapshot_every` 也已实现（默认关）→ **Stage 1 缺的是「入口没用它」。**

---

## §23 Stage 1 — Persistent World（2026-09-24 交付 ✅）

### 23.0 阶段目标

**核心命题（验收的唯一判据）**：

```
continuous run  ≡  snapshot → stop → restore → continue      （逐位一致）
```

★ **警示（用户原话）**：不许因「`SnapshotStore`、event stream、`--measured` 已经存在」
就把 Stage 1 标成「基本完成」。本阶段要验证的是**机制是否形成闭环**，不是「类和文件存在」。

### 23.1 三项锁定裁定（用户 09-24 拍板，措辞即口径）

#### A. ExperimentStore —— **只做登记**

> `ExperimentStore` 只负责实验目录的创建 / 登记 / 定位 / manifest 读写。
> **不接管** event / metrics / life_trace / snapshot 的写盘，**不接管** restore。
> `SimulationEngine` 仍然是**唯一**的运行数据写盘入口与 snapshot / restore 权威。

理由：`engine.py` 已在写四路 jsonl + `SnapshotStore`，另起一套写盘权威 = 制造第二个真相源。

#### B. e001 入口 —— **改造现有入口**

> e001 通过**改造现有入口**跑通，不新增平行的 official runner。
> （`cmd_run` 保持可用；`experiment` 只是新增子命令组，不是在旁边再搭一套。）

#### C. Event Durability —— **行缓冲 + fsync**

> 正式实验与 restore 验收**必须**使用 durable mode：
> `write → flush → fsync`，保证进程被强杀时已提交事件不丢。

### 23.2 目录口径（用户锁死）

| 项 | 口径 |
|---|---|
| 实验根 | **统一** `runs/experiments/<experiment_id>/` |
| 旧路径 | `runs/environments/<id>/` **废弃**（不再新开） |
| `e000` | 历史产物，**不动**；Stage 1 新实验**从 e001 起** |
| ID 格式 | `^e\d{3,}$` |

实验目录内容：

```
runs/experiments/<experiment_id>/
├── manifest.json
├── config/resolved.yaml
├── events.jsonl
├── life_trace.jsonl
├── metrics.jsonl
├── population.jsonl
└── snapshot/tick_%08d.pkl
```

### 23.3 交付物

| 文件 | 性质 | 说明 |
|---|---|---|
| `simulation/persistence.py` | 新增 | `ExperimentStore`（只登记）+ `ExperimentManifest`（frozen dataclass） |
| `simulation/world_session.py` | 新增 | `WorldSession`（typed dataclass）+ `SessionStatus`；`create()` / `resume()` |
| `simulation/tests/test_world_session.py` | 新增 | 32 tests |
| `simulation/tests/test_architecture_boundaries.py` | 新增 | 9 tests（依赖铁律可执行化） |
| `simulation/engine.py` | 最小适配 | `EngineConfig.durable` + `_flush()` 加 `os.fsync` |
| `simulation/cli.py` | 最小适配 | 新增 `experiment start` / `resume` / `info` |

**明确未改动**：`SimulationEngine.verify_restore()`、`SimulationEngine.resume_organism()`、
`SnapshotStore`、`cmd_run`、`life/`、`bridge/`、`ldm/`、`soft_environment/`。

### 23.4 双通道恢复（本阶段的核心机制）

```
世界状态  ←  SoftEnvironment.restore(snapshot_blob)        # 含 RNG state
生物历史  ←  SimulationEngine.resume_organism(trace_path)   # life_trace.jsonl
```

- **RNG state 已在快照内**（`soft_environment/environment.py:342`），restore 时
  `rng.setstate(payload["rng_state"])` → 这才是**跨进程逐位一致**的根本保证。
- **`_history` 住在 bridge，不进 `SoftWorldState` 快照** → 必须单独从 `life_trace.jsonl` 重建。
- **`create()` 与 `resume()` 必须对称挂 organism**，否则静默分叉。

### 23.5 验收证据（全部实测）

| Gate | 要求 | 结果 |
|---|---|---|
| **6** | 1 / 10 / 100 / 1000 tick restore 全部通过 | ✅ 参数化 + **真跨进程**（新解释器 `subprocess`），逐位一致 |
| **9** | existing 1048 tests 不回归 | ✅ 全量 **1089 / 0 / 0 / 0**（1048 + 41 新增） |
| **10** | `life/` hash 保持完全一致 | ✅ `[CLEAN]`，12 文件 sha256 全匹配，exit 0 |
| **11** | ④-2 checkpoint SHA256 不变化 | ✅ mtime 停在 09-22 17:11 / 17:32，未被触碰 |
| **12** | 没有新增跨层 import | ✅ 架构测试 9 / 9 |
| — | CLI 三件套 | ✅ `start` / `info` / `resume` 全通；resume `60 → 80`，`event_seq` 73 → 97 单调 |

### 23.6 本阶段修掉的 5 个真实缺陷（**全部属静默失败**）

1. `resolved.yaml` 静默不写 —— `SoftEnvConfig` 无 `to_dict()`，传 `None` 被跳过。
   修：`dataclasses.asdict`，**取不到就抛**。
2. `snapshot_every` 未注入引擎 —— 修：`_with_snapshot_every()`，create / resume 都注入。
3. `create()` / `resume()` 挂 organism 不对称 → 指纹分叉 —— 修：`_start_world` / `_restore_world` 对称。
4. `_flush()` 用 `os.fsync` 但 `engine.py` 没 `import os`。
5. CLI `resume` 分支缺 `--snapshot-every` → `AttributeError` —— 修：加参数 + manifest 值兜底。

### 23.7 新增坑（进 APPENDIX §13.7）

- **AST 架构锁会抓出历史违规** → 建 `EXEMPT_PREFIXES`（只允许 `soft_environment/adapters/` 与 `/tests/`），
  并加 `test_exempt_list_is_not_a_blanket_escape` **防豁免表退化成后门**。
- **config 序列化用 `dataclasses.asdict`**；取不到必须抛，**不返回 `None`**。
- **探针脚本每段必须 `close()`** —— 缓冲写不 close 不刷盘，sha 恒为空文件
  （这**正是 durable 模式的动因**）。

### 23.8 现状 ≠ 要求（留给后续 Stage）

- `experiment` CLI **只覆盖 e001 单生物**；**多生物 Population 属 Stage 2**。
- `e000` 空目录占位、未触碰。
- 四组开关 CLI（`--disable-learning/-evolution/-disturbance/--brain`）**仍未实现**。

---

## §24 Stage 2 — Population（2026-09-25 交付 ✅）

### 24.0 阶段目标

```
一个持久 World
        │
        ├── Organism A / B / C / D
        │        ↓
        │   共享环境资源（food pool）
        │        ↓
        │   各自 Observation → 各自 Decision → 各自 Action
        │        ↓
        │   共享 Environment consequence
        │        ↓
        └── 各自 energy / health（状态自然分化）
```

**不是**「把 `organism_id` 从单值改成 list」。核心命题是：

> **Population = 同一个世界中的多个独立生命体，它们共享环境，
> 但状态、行为、资源结果和生命周期相互独立。**

### 24.1 边界（用户锁定）

| 本阶段做 | 本阶段不做 |
|---|---|
| Population state | reproduction |
| 多 organism 同时存在 | generation |
| organism identity | genome |
| shared environment | mutation |
| shared food / resource pool | learning |
| per-organism observation | memory |
| batch Brain decision（**基础设施，不启用**） | root |
| per-organism action | privilege escalation |
| per-organism energy / health | Soft Environment self-modification |
| death terminal | Evolution Success |

```
Stage 1  Persistent World              ✅
Stage 2  Persistent World + Population ← 本次
Stage 3  Population + Lifecycle
Stage 4  Population + Shared Brain
```

### 24.2 四条最终裁定（用户 2026-09-25 拍板，措辞即口径）

#### Q1 — Population ownership：**Thin Read-Only Population View**

> 不建立 `PopulationManager` 作为第三状态真相源。
> `SoftWorldState.organisms` 继续作为**世界状态权威**；
> `SimulationEngine._organisms` 继续作为 **runtime 权威**。
> 新增 `bridge/population.py` 时，只提供：
> `living_view(state)` / `get(state, organism_id)` / stable iteration / alive filtering。
> **不得**：持有状态 / 缓存状态 / 创建 runtime / add-remove organism / 修改 WorldState。
> `organism_id` 是唯一 identity key。

#### Q2 — Batch Brain

> 新增 `step_organisms_batch(...)`；保留 `step_organism(...)`。
> 既有单 organism 路径不得破坏。批量路径**不得复制整套 organism logic**。
> 统一使用共享内部阶段：`observe → build context → decide → validate → execute → commit`。
>
> ```
> Batch 模式：N × observe → N × context → 1 × decode_batch(N)
>             → N × validate → N × execute → N × commit
> ```
>
> 同一 tick 内 `observe/decision` 可以批量；
> `execute/commit` **必须按稳定 `organism_id` 顺序**执行，以保证 deterministic
> resource competition。

#### Q3 — Population CLI

> 正式增加 `--population N`，**默认 `N = 1`**（旧 Stage 1 行为保持兼容）。
> Stage 2 第一实验：`--population 4`。
> 最终 resolved config / manifest **必须记录 population value**。
> **不得由 runner 隐式修改 population。**

#### Q4 — Isolation acceptance

**State ownership**：必须证明 `id(A.record) != id(B.record)`，
并做 **deep mutation isolation**（改 A 的 energy/health/location/nested 字段，`B_after == B_before`）。
Runtime 也必须 `runtime_A is not runtime_B` 且各自绑定正确 `organism_id`。

**Death isolation**：A 进入终态后，`A.alive == False`，同时 B/C/D
**remain present / identity unchanged / state unchanged / runtime association unchanged**。
不得因 A death 导致其他 organism 被删除或污染。
**A 的 runtime 是否在 death 后立即移除，留给 Stage 3 Lifecycle 决定；Stage 2 不预设。**

**Identity invariance / anti-cheat**：**不采用** AST 全局禁止 `organism_id == ...`，
改用**行为不变性测试** —— 在 same seed / same world / same physical state /
same resources / same Brain 下，**仅改变 `organism_id`**，要求
`observation / decision / action / state transition` 保持一致。
允许变化：`trace identity` / `event identity metadata`。
**禁止 organism identity 被隐式当作人格/行为参数。**

### 24.3 Batch Semantics Final Ruling（用户 2026-09-25，**关键裁定**）

**采用 Option D**：

> **Stage 2 的正式实验语义 = 串行 `observe → decide → execute → commit`。**
> `step_organisms_batch()` 保留，但**不进入 Stage 2 主实验、主指标和验收结论**。
> `batch_brain` **默认关闭**。

**为什么**（这不是实现细节，是**世界动力学定义**）：

```
串行：  A.observe → A.execute → B.observe → B.execute
        B 的 observe 看得到 A 吃完后的世界

批量：  A.observe ┐
        B.observe ┴→ decide → A.execute → B.execute
        B 的 observe 看到的是 A 吃之前的世界
```

**实测证据**（seed=11, tick 7, `population=4`）：

| | org_000003（与 org_000001 同 zone） |
|---|---|
| 串行 | `eat` → energy **76.26** |
| 批量 | `None`（食物已被 001 吃掉）→ energy **54.14** |

该差异记为 **`experimental semantic difference`**，**不是 bug**。

**三条硬限制（用户明令）**：

```
1. Stage 2 official experiment 禁止开启 batch_brain
2. 不得为了让 serial / batch fingerprint 相同而修改当前世界语义
3. 不得把 batch 路径的 fallback 结果写成"batch Brain 实验结果"
```

**Stage 4 前置要求**：在重新启用 batch Brain 之前，必须先正式定义
`tick observation boundary / decision boundary / execution order / resource conflict semantics`。
推荐最终采用**同步离散 tick**：

```
World(T)
    ↓
freeze observation boundary
    ↓
N observations → N decisions → stable-order execution
    ↓
World(T+1)
```

此后 serial decision implementation 与 batch decision implementation
**必须在相同输入下产生相同 `World(T+1)`**。只有满足这一条件，
batch 才能作为 **implementation optimization**，而不再是 **experimental factor**。

### 24.4 交付物

| 文件 | 性质 | 说明 |
|---|---|---|
| `bridge/population.py` | 新增 | 薄只读视图：`living_view` / `view` / `get` / `ids` / `living_ids`。零状态、不缓存、不建 runtime |
| `bridge/loop.py` | 重构 | 拆出 `_observe_one` / `_commit_one` / `_record_dead_skip` 三阶段；新增 `step_organisms_batch` / `commit_plan` / `note_dead_skip`。**`step_organism` 保留** |
| `simulation/engine.py` | 扩展 | `EngineConfig.batch_brain`（默认 False）；`resume_all_organisms()`（**新增方法，不改 `resume_organism` 契约**）；`_drive_organisms` 分串行/批量；`batch_stats` 诊断四元组 |
| `simulation/persistence.py` | 扩展 | `ExperimentManifest.population` 顶层字段 + `register(population=...)` |
| `simulation/world_session.py` | 扩展 | 挂**全部**生物（`resume_all_organisms`）；`_assert_population_attached()` 运行时守卫；**拒绝 `batch_brain=True`** |
| `simulation/cli.py` | 微调 | `--population` help 更新（参数原已存在） |
| `simulation/tests/test_population.py` | 新增 | 28 tests |

**未改动**：`life/`、`ldm/`、`soft_environment/`（除 `state.py` 只读使用）。

### 24.5 关键发现：现状比预期靠前

核查后发现**大部分能力已经存在**，「Stage 2 的缺口不是把单值改成 list」：

| 层 | 现状 |
|---|---|
| `SoftEnvConfig.population` | ✅ 配置项已存在 |
| `SoftEnvironment._bootstrap()` | ✅ 已能生成 N 个独立 `OrganismRecord`，各自随机 location |
| `SoftWorldState.organisms` | ✅ 本来就是多生物容器（dict 插入序） |
| `SimulationEngine._organisms` | ✅ 本来就是 list，`attach_organism()` 含去重 |
| `SimulationEngine._drive_organisms()` | ✅ 已遍历全部 |
| `life_trace` | ✅ 已按个体分行 |
| `observe(state, rec, ...)` | ✅ 天然 per-organism |
| `decode_batch(contexts)` | ✅ 已存在，且 `decide()` = `decode_batch([ctx])[0]` |

**真正的缺口只有一处**：`resume_organism()` 只取 `ids[0]` →
世界里有 4 个生物只有 1 个挂 runtime，其余是**僵尸记录**。

### 24.6 验收证据（全部实测）

| 项 | 结果 |
|---|---|
| **新增测试** | ✅ `test_population.py` **28 / 0 / 0 / 0** |
| **全量回归** | ✅ **1117 / 0 / 0 / 0**（Stage 1 基线 1089 + 28 新增，**零回归**） |
| **Gate 10** `life/` hash | ✅ `[CLEAN]`，12 文件 sha256 全匹配 |
| **Gate 11** ④-2 ckpt | ✅ `p4d_natural` = `bdfbaa1b40cde9ac…`、`p4d_pressure` = `7f1c7153bbf70003…`（与 Stage 1 一致） |
| **Q4-1** state ownership | ✅ `id(A) != id(B)`、`runtime_A is not runtime_B`、deep mutation 后 `B_before == B_after` |
| **Q4-2** death isolation | ✅ B/C/D 仍存在 / 状态未变 / runtime 关联未变 |
| **Q4-3** core invariants | ✅ 无 duplicate / missing runtime / orphan runtime |
| **跨进程 restore** | ✅ 4 生物 world 逐位一致（含 RNG state） |

### 24.7 首个正式实验 `runs/experiments/e001`

```
seed = 20260925    population = 4    ticks = 1000
snapshot_every = 100    brain_mode = rule    durable = on
learning = OFF    mutation = OFF    disturbance = OFF
fingerprint = 9c2158dbfe517360102f481b0e6a7cb7768a642a5a30ff2f0725b6bcfdb91187
```

| oid | 存活 tick | 结局 | 死因 | 动作分布 |
|---|---|---|---|---|
| org_000001 | 383 | 死 | STARVATION | search 301 / eat 17 / rest 65 |
| org_000002 | 312 | 死 | STARVATION | search 229 / eat 12 / rest 67 / move 4 |
| org_000003 | 307 | 死 | STARVATION | search 243 / eat 14 / rest 47 / move 3 |
| org_000004 | **1000** | **活到终局** | — | search 647 / eat 39 / rest 314 |

`food_alive`：16 → 41（tick 500）→ 94（tick 1000，后期无人吃，食物堆积）。

**★ 这是项目第一次得到**：

```
一个持久世界 + 4 个独立 organism + 共享资源 + 独立行为 + 自然状态分化
```

而**不是**又一次「接口已经支持多生物」。
四条完全不同的人生，**代码里没有任何一行按 id 分配行为** ——
差异 100% 来自「初始状态 + 位置 + 环境 + 历史后果」。

### 24.8 本阶段修掉的 2 个真实缺陷

1. **`resume_organism` 返回值形状被改坏** —— 我一度把「省略 id → 挂全部」
  塞进原方法并返回 list，导致既有测试
   `test_resume_organism_infers_the_only_organism` 的 `rt.organism_id` 变成
   `AttributeError`。修法：**保持原方法契约不变**，新增 `resume_all_organisms()`。
   ★ 教训：**新能力走新方法名，老契约不动** —— 改返回值形状是最隐蔽的破坏。
2. **`--population` help 文本过时**（写着"Phase 2a 是状态占位，无行为"），
   与 Stage 2 现实不符。已更新。

### 24.9 现状 ≠ 要求（留给后续 Stage）

- **`move` 仍未成为主要行为**：e001 里 `move` 只出现 7 次（4+3），
  ①④-3 的稀有类塌缩限制仍在。
- **死亡后 runtime 不摘除**（Stage 2 不预设，归 Stage 3 Lifecycle）。
- **批量路径未进入任何正式结论**（Batch Semantics Final Ruling）。
- **reproduction / generation / genome / mutation / memory / learning** 全部未实现。

---

## §25 Stage 3 — Lifecycle（2026-09-25 交付 ✅）

### 25.0 阶段命题

Stage 3 回答三个问题：

```
1. 一个生物真正死亡之后，世界如何继续运行？
2. 一个活着的生物能否真正进入繁殖条件？
3. 生命周期是否成为统一 tick 链的一部分？
```

**不是**「把 death / reproduction / generation / genome / mutation 一次全做」。
Stage 3 只做 **Death lifecycle + Reproduction lifecycle boundary**；
`Generation / Genome / Mutation` 明确留到 **Stage 5**（用户边界）。

### 25.1 架构铁律（用户 2026-09-24 定，不得违反）

```
SimulationEngine
        │
        ├── Population view        → WorldState.organisms（历史档案）
        │                            + Engine._organisms（活跃 runtime）
        ├── Life runtime           → bridge.loop.OrganismRuntime
        └── Lifecycle coordinator  → simulation/lifecycle.py（新增）
                ├── death                 （life 判 + bridge 译 + engine 摘）
                └── reproduction event    （本阶段：资格 + 事件边界）
```

- **不让 `Population` 负责 death**
- **不让 `Brain` 负责 reproduction**
- **不让 `Environment` 直接创建"智能 child"**
- **`life/` 继续冻结** —— 实测 `[CLEAN]`（12 文件 sha256 全匹配）

### 25.2 交付内容

| 子任务 | 落点 | 关键机制 |
|---|---|---|
| **3.1 Death ownership** | `engine.py` | `WorldState.organisms` 留档案；`Engine._organisms` 摘 runtime（`_prune_dead_runtimes()` 幂等）；`_active_organism_ids()` 驱动入口过滤。**不 `del` 尸体** |
| **3.2 四口径** | `state.py` / `engine.py` / `world_session.py` | `total / alive / dead / active_runtimes`；新增 `dead_organisms()` / `population_counts()`；`population.jsonl` 加 4 列（旧列口径不变） |
| **3.3 terminal transition** | `bridge/loop.py` | 死后不再 action（引擎**不驱动**，而非"驱动了但跳过"）；新增**死因证据列**（`age_at_death / lifespan / energy_at_death / health_at_death / suspicion_at_death / flagged_at_death`）让死亡**可自证** |
| **3.4 AGE_LIMIT 链路** | `config.py` / `cli.py` | `--organism-lifespan`；判定点 `bridge.actions.check_and_apply_death` 第 ③ 步；`SoftEnvConfig.__post_init__` 拒绝 `0`/负数 |
| **3.5 繁殖边界** | **`simulation/lifecycle.py`（新建）** | 独立可计算的 `evaluate_eligibility()`；`LifecycleCoordinator.plan_births()` 只**提案**；`SoftEnvironment.create_child()` 只**写世界**；engine `_apply_reproduction()` **落账** |

### 25.3 四条设计裁定

#### 裁定 A — 过滤式摘除，不是就地删除

```
每 tick 尾部幂等摘除（_prune_dead_runtimes）
+ 驱动入口过滤（_active_organism_ids）
```

理由三条：① 不在遍历中改列表；② **无跨 tick 状态**（`rec.alive` 住快照 → restore 后自动一致）；
③ 幂等且可撤销（`resume_all_organisms` 再挂即可）。

#### 裁定 B — `active_runtimes` 的口径 = **进入驱动名单的个体**，不是"产出 trace 行的"

死亡发生在驱动**内部**（`_commit_one` 的终态判定）。所以终态那一 tick：
`active_runtimes` 仍含它，`alive` 已经不含 —— **这个差值正是"终态发生在这一 tick"的证据**。

#### 裁定 C — 繁殖的 `cooldown` 状态**不进快照**

- 进快照要改 `OrganismRecord` 契约（影响 `to_dict()` / 指纹 / 所有既有基线）
- 不进快照 → restore 后协调器是新的 → **`cooldown=0`（默认）时两者完全等价**，
  只有显式开冷却的实验才看到差别
- 这件事**写成契约**（`test_cooldown_is_coordinator_state_and_not_persisted`），不当隐藏 bug

#### 裁定 D — `plan_births()` **零 RNG 影响**

child 位置 = parent 当前分区（**不 `randrange`**）。
否则"开不开繁殖"会改变世界的食物/进程随机流 → Stage 1/2 的确定性锚点全废。
**实测**：开/关繁殖两条路径的**食物序列 + 进程序列 + 事件序列 + RNG state + 世界指纹**
全部逐位一致。

### 25.4 15 条关键验收（全部通过）

| # | 验收 | 证据 |
|---|---|---|
| 1 | alive organism 才能被 drive | `_active_organism_ids()` 过滤 `rec.alive` |
| 2 | dead organism 永远不会再次 action | `test_a4_dead_organism_takes_no_further_action`（断言收紧为 `== steps_at_death`） |
| 3 | death record 永久保留 | `e002`：`total=4` 恒定 20 tick |
| 4 | dead runtime 从 active execution 集合移除 | `e002`：tick 7 起 `attached=0`；`test_a4_dead_runtime_is_detached_from_driving` |
| 5 | 其他 organism 不受 death 污染 | `TestDeathIsolation`（2 条） |
| 6 | alive/dead/active 三种统计一致 | `total == alive + dead` 恒成立（台账逐行断言） |
| 7 | **AGE_LIMIT 可真实触发** | `e002` tick 6：4 条 `ORGANISM_DIED / AGE_LIMIT / age=6` |
| 8 | STARVATION 可真实触发 | `TestStarvationStillReachable`（2 条） |
| 9 | death event 顺序稳定 | `e002`：seq 7–10 单调 |
| 10 | snapshot/resume 后 death 状态保持一致 | **实测跨进程**：tick 9 → 恢复 → 跑完 11 tick → 指纹逐位一致 |
| 11 | reproduction eligibility 可独立计算 | `evaluate_eligibility()` **纯函数**，不跑世界不改状态 |
| 12 | child identity 与 parent 不冲突 | `e005`：child `org_000003/4/5/6`，parent `org_000001/2` |
| 13 | child record/runtime 完全独立 | `e005`：`total == alive == attached` 恒成立 |
| 14 | parent history 不被 child 覆盖 | `test_parent_history_is_not_overwritten_by_child` |
| 15 | Stage 1/2 全部回归 | 见 §25.6 |

### 25.5 两个正式实验（可控、无作弊）

#### `e002` — age-limit scenario（Stage 3 主实验）

```
--seed 11 --population 4 --organism-lifespan 6 --ticks 20 --snapshot-every 3
```

| tick | total | alive | dead | active | attached | 说明 |
|---|---|---|---|---|---|---|
| 1–5 | 4 | 4 | 0 | 4 | 4 | 存活期正常驱动 |
| **6** | 4 | **0** | **4** | **4** | 4 | **同 tick 全部到寿**；`active=4 ≠ alive=0` 是终态证据 |
| 7–20 | 4 | 0 | 4 | **0** | **0** | **世界继续运行 14 tick**，死亡档案保留 |

- `ORGANISM_DIED` × 4，全部 `cause=AGE_LIMIT`、`age=6`、seq 7–10 单调
- 指纹 `e1f831a88570f5ed…`
- **不是** `if tick == 100: kill()` —— 是 `organism.age → AGE_LIMIT → 现有 death rule`
- **跨进程恢复**：从 tick 9 快照恢复 → 跑完 → 指纹**逐位一致**

#### `e005` — reproduction boundary scenario（Stage 3.5 主实验）

```
--seed 11 --population 2 --reproduction-energy 30 --reproduction-min-age 2
--reproduction-max-population 6 --ticks 12
```

| tick | total | alive | active | births | proposed | blocked |
|---|---|---|---|---|---|---|
| 1 | 2 | 2 | 2 | 0 | 0 | **2**（`age=1 < min_age=2`） |
| 2 | 4 | 4 | **2** | 2 | 2 | 0 |
| 3 | 6 | 6 | 4 | 2 | 2 | 2 |
| 4–12 | **6** | 6 | 6 | 0 | 0 | **6**（容量满） |

- 血缘：`org_000003→001`、`org_000004→002`、`org_000005→001`、`org_000006→002`
- 事件 `REPRODUCTION` / `ORGANISM_BORN` **成对**，seq 3–6、8–11 单调
- `generation` 全部 `0`（**与 parent 同代**）—— Stage 3.5 边界，`N+1` 归 Stage 5
- 指纹 `262b748980f14db9…`

### 25.6 验收数据（全实测）

| 项 | 结果 |
|---|---|
| `simulation/tests + bridge/tests + soft_environment/tests` | **892 / 0 / 0 / 0** |
| └ 其中 `test_lifecycle.py` | **51 / 0 / 0**（Stage 3 的 31 + Stage 3.5 的 20） |
| 锚点组（`test_budget` + `test_measured` + `test_ruling5`） | **90 / 0 / 0** |
| `life/` 冻结 | **[CLEAN]**（12 文件 sha256 全匹配） |
| Stage 2 基线 | 872 → 892（**+20，零回归**） |
| ④-2 ckpt / target head / move 数据集 | **未触碰**（Stage 3 不需要重训 Brain） |

§ 已知既有 flaky（**与 Stage 3 无关**）：
`bridge.tests.test_brain::test_loaded_policy_only_ever_emits_organism_tools`
用**随机初始化**模型断言 `invalid_outputs == 0` —— 概率性断言。
单跑 1/0/0；两次全量跑分别 1 fail / 0 fail。Stage 3 未碰 `ldm/` 与 `bridge/brain`。

### 25.7 本阶段修掉的 3 个真实问题

1. **`test_a4_dead_organism_takes_no_further_action` 语义冲突**
   原断言 `== steps_at_death + 1`（期望死后补一条 `{"skipped": "dead"}`）。
   Stage 3 摘除后，引擎**根本不驱动**死 runtime → 断言收紧为 `== steps_at_death`
   （更严格：不是"动了但被跳过"，而是"不在名单里"）。
   去重契约本身没删 —— 仍由 `bridge/tests/test_loop.py` 直接覆盖。
2. **`test_a4_trace_fields_never_re_derives_from_the_step_buffer` 前置条件消失**
   改用 `rig.runtime._step_organism()` 直接调用来复现原意。核心判据（**不从缓冲反推**）一字未变。
3. **`world_session._assert_population_attached()` 从 `⊆` 收紧为 `==`**
   Stage 2 的注释"由 Stage 3 决定"正式裁定：**不保留死者 runtime**。
   Stage 3.5 起追加"繁殖产出的孩子必须同步 attach"（否则下一次断言当场炸）。

### 25.8 现状 ≠ 要求（留给后续 Stage）

- **`genome` / `mutation` / `fitness` / `selection` / `Generation N+1`** —— 全部 **Stage 5**。
  Stage 3.5 的 child 是**克隆语义**（`generation` 与 parent 相同，能量都是初值 62.0）。
- **Reproduction 不由 Brain 触发** —— 大脑可以"想"繁殖（`reproduce → replicate` 未启用），
  但**裁定权在世界侧**。让 Brain 参与繁殖是 Stage 4/5 的议题。
- **`cooldown` 不跨 restore**（裁定 C）。
- **`move` 稀有类塌缩**（④-3 已知限制）仍未解决。
- **Stage 4 = Shared Brain**（Population + 一个共享决策模型）。
