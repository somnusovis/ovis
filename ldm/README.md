# LDM — Local Decision Model（本地决策模型）

按 `deep-research-report.md` 技术方案实现的**低耦合、模块化本地决策模型系统**：
模型根据**本机结构化状态**决定**调用何种工具（及参数）**，不处理自然语言。
系统由环境采集层、世界状态层、工具插件层、上下文构建层、决策模型接口、
动作验证层、执行层和主循环组成，模块间仅通过**统一的 JSON/Pydantic 协议**交互。

与之配套的**训练数据工厂**是独立包 [`dataset_generator/`](../dataset_generator/README.md)
（合成世界 → 任务 → Ground Truth → 教师示范），见下文「训练闭环」。

## 目录结构

```text
ldm/
├── core/                 # 协议与接口:schemas(world/tool/decision/observation/trajectory)+ protocols
├── environment/          # 环境采集:system/hardware/filesystem/process/network/runtime + manager
├── world/                # 世界状态:SQLite 存储、实体/关系建模、快照 Diff、观察回写
├── tools/                # 工具注册表 + capability + executor
│   └── plugins/          # 真实机器插件:read_file / list_dir / run_command / get_process / get_network
├── context/              # 上下文构建:相关性筛选 → 压缩 → 预算控制 → DecisionContext
├── model/                # 决策模型:RuleBasedModel(规则/Dummy)+ TorchDecisionModel(结构化)
├── agent/                # 主循环 AgentLoop、Scheduler、TerminationPolicy
├── executor/             # Validator(权限/参数/目标校验)、ToolExecutor、沙箱
├── data/                 # TrajectoryRecorder(JSONL)、Exporter(脱敏/过滤导出)
├── training/             # 训练闭环:pipeline / exp_train / cli(ldm-train)
├── evaluation/           # 评测:metrics / evaluator / offline / confusion / ablation /
│                         #   baselines / probes / rollout / teacher_agreement /
│                         #   decision_canonical / exp_eval / exp_report /
│                         #   real_loop / real_eval / real_ground_truth
├── cli/                  # ldm 命令行
├── configs/              # tiny_model / small_model / small_model_v2 / small_model_v2_hn
└── tests/                # pytest 单元 + 集成测试
```

## 协议（方案第 2 节）

| 协议 | 位置 | 说明 |
|---|---|---|
| `WorldState` / `EnvironmentEvent` | `core/schemas/world_state.py` | 系统状态快照与采集事件 |
| `ToolSpec` | `core/schemas/tool_spec.py` | 工具能力描述（参数/权限/风险） |
| `Decision` | `core/schemas/decision.py` | 模型输出：tool_call / finish / invalid |
| `Observation` | `core/schemas/observation.py` | 工具执行结果 |
| `TrajectoryStep` | `core/schemas/trajectory.py` | 每步完整轨迹（JSONL，用于训练） |

**真实机器插件**（`tools/plugins/`，5 个）：`filesystem.read`(read_file)、
`filesystem.list`(list_dir)、`system.command`(run_command，高风险)、
`process.inspect`(get_process)、`network.sockets`(get_network)。

> **合成工具集**（训练数据里使用的 10 个）定义在 `dataset_generator/tools/`，
> 与真实插件同 ID 但语义受控：`filesystem.list / filesystem.stat / filesystem.read /
> process.list / process.inspect / network.sockets / network.interfaces /
> runtime.list / service.list / finish`。

## 快速开始

依赖：Python ≥ 3.10，`pydantic>=2.5`、`psutil>=5.9`、`PyYAML>=6.0`；模型训练/推理可选 `torch>=2.0`。

```bash
pip install -e .            # 或直接在项目根目录使用
python -m ldm.cli.ldm_cli --help
```

### 环境采集验收（方案 3.1）

```bash
ldm inspect                 # 打印完整 WorldState JSON
ldm tools                   # 列出已注册工具及权限/风险
```

### 用规则模型跑一个完整任务（方案 3.8 验收）

```bash
ldm run --task read_config --path ./某目录          # 找到并读取配置文件
ldm run --task find_file --arg suffix=.py --path .  # 查找文件（自动探索子目录）
ldm run --task check_port --arg port=8080           # 查询端口占用进程
ldm run --task inspect_process --arg pid=1234       # 查询进程详情
ldm run --task list_dir --path .                    # 列目录
```

输出示例：

```text
task:       READ_CONFIG {}
episode:    E2eaa0eab
  step 1: tool_call filesystem.read {"path": ".../config.yaml"}
  step 2: finish  # read_completed
stop:       finished
success:    True
trajectory: ...
```

### 轨迹导出与脱敏（方案 9 节）

```bash
ldm run --task read_config --trajectory-out traj.jsonl
ldm export --in traj.jsonl --out clean.jsonl --mask-ips   # 凭证字段默认掩码，IP 可选
```

### 真实机器只读闭环（Phase 10）

```bash
ldm run-real                # 真实机器只读闭环，产物落 runs/
ldm real-eval               # 固定任务评估 + transfer 报告
ldm real-trajectory         # 查看已保存的真实轨迹（脱敏）
```

## 安全模型（方案 3.3/3.6/5 节）

- **权限标签**：`read / write / execute / query / system`。默认仅授予
  `read + query`；`system.command` 需要显式授予 `execute`（CLI 用
  `--allow-execute`，代码里传 `granted_permissions`）。
- **沙箱**：文件读写限制在沙箱根目录内（环境变量 `LDM_SANDBOX_ROOTS`
  扩展，默认为当前目录 + 系统临时目录）；命令执行**禁用 shell**、
  **程序白名单**（`LDM_ALLOWED_COMMANDS` 追加）、超时与输出截断；
  全程不使用 `eval/exec`。
- **Validator**：工具存在 → 参数类型/必填/未声明拒绝 → 权限 → 目标实体存在。
  错误码：`TOOL_NOT_FOUND / INVALID_PARAMS / PERMISSION_DENIED /
  INVALID_TARGET / PATH_FORBIDDEN`。
- **终止策略**：finish / `max_steps`（默认 20）/ 连续非法动作 3 次即终止。

## 决策模型（方案 4 节）

- `RuleBasedModel`：规则策略，覆盖 READ_CONFIG / READ_FILE / FIND_FILE /
  LIST_DIRECTORY / IDENTIFY_PORT_OWNER / INSPECT_PROCESS 六类任务，
  无须训练即可驱动主循环（验收与演示使用）。
- `TorchDecisionModel`：结构化决策模型 —— 实体/关系编码器（哈希嵌入）
  + Relation-aware Transformer + Action/Target/Arguments 三输出头。
  默认规模（`configs/small_model*.yaml`）：**6 层 × 256 hidden × 4 头，
  ffn×10，hash_buckets 4096，max_entities 64，max_actions 16，≈10M 参数**；
  含 `train_batch` 训练接口，输出经 argmax 解码为合法 `Decision`。
  配置分四档：`tiny_model` / `small_model` / `small_model_v2`（Dataset v2）/
  `small_model_v2_hn`（v2 + 错题回灌）。

替换模型只需实现 `decide(context: dict) -> Decision` 接口
（`core/protocols/model_interface.py`），主循环与其余模块零改动。

## 世界状态（方案 3.2/7 节）

- SQLite 三表：`entities(id, type, data)`、`relations(src, name, dst)`、
  `snapshots(id, timestamp, changes)`。
- 采集结果自动转为实体图（machine/file/directory/process/interface/ip），
  文件→目录建立 `located_in`，机器→网卡 `has_interface`，
  进程→端口 `listens_on`（由 `network.sockets` 观察回写生成，
  可直接回答"哪个进程监听 8080 端口"）。
- 每次变更记录 `added/removed/modified` Diff 快照，用于审计与训练数据生成。

## 测试

```bash
python -m pytest            # 211 项:单元 + 集成(含真实端口归属、权限拒绝、终止策略)
```

覆盖方案第 10 节场景：环境边界（采集失败降级/截断）、工具失败（文件不存在/
白名单拒绝/权限拒绝）、完整 Agent 流程、协议序列化回环、轨迹脱敏。

## 训练闭环（Agent Learning System）

LDM 的核心优势：**它天然自带训练数据工厂**。系统按三阶段组织自改进闭环，
训练代码只依赖 core 协议与轨迹格式，不反向依赖任何具体 Agent 实现：

```text
ScenarioGenerator ──► Teacher Agent ──► Trajectory DB ──► DatasetBuilder
(合成环境, dataset_generator)  (规则/LLM/集成)   (State→Action→Obs)   │
                                                            ▼
HardExampleStore ◄── EvaluationAgent ◄──── 学生考试 ◄──── BCTrainer
 (错题回灌)          (标准答案+教师对齐)     (Torch LDM)      ▲
       └──────────────────────┴─────────────────────────────┘
```

### 三阶段

1. **Agent 教它（行为克隆）**：`Teacher` 在合成环境里做示范，轨迹转成
   `(context, correct action)` 样本，`BCTrainer` 按 **课程分级**训练小模型
   （action + target + args 三头联合损失）。
2. **Agent 制造数据**：`ScenarioGenerator`（在 `dataset_generator/`）合成环境 ——
   受控模拟工具（假进程/假端口/假文件系统）+ 瞬时故障注入（错误恢复）、
   工具组合（端口→进程→详情），可无限生成；教师轨迹按 **Reward 表**
   打分，失败示范被过滤。
3. **Agent 负责考试**：`EvaluationAgent` 用标准答案 + 教师逐步对齐双通道
   评分，产出方案第 10 节五项指标（完成率/工具/参数/有效行动/恢复率），
   失败样本自动诊断错误类型并写入 `HardExampleStore`，按 `hard_ratio`
   混入下一轮训练。

### 奖励表（training/reward）

正确工具/目标/参数 +1 · 关键观察 +5 · 完成任务 +10 · 重复调用 −1 ·
非法动作 −5 · 工具失败 −2 · 超步数 −5。纯函数实现，后续 RL
（reset/step 训练环境）可直接复用。

### 命令（ldm-train）

```bash
ldm-train pipeline --rounds 2 --n-train 16 --n-eval 8 --levels 1-6 \
    --config ldm/configs/tiny_model.yaml --out runs/exp1
```

子命令一览：

| 子命令 | 用途 |
|---|---|
| `pipeline` | 生成→教学→BC训练→考试→错题回灌 完整闭环 |
| `generate` / `collect` / `train` / `eval` | 单步：场景 / 教师示范 / BC 训练 / 学生考试 |
| `compare` | 对比 synthetic / real 指标（Phase 10） |
| `llm-check` | LLM 教师凭证/连通性自检（Phase 10 §十四） |
| `teacher-agreement` | 两教师决策一致性（Phase 10 §十五） |
| `ablation` | EXP-A/B/C 统一评测网格（Phase 10 §十八） |
| `confusion` | 教师强制逐步混淆矩阵（Phase 10.6） |
| `mine-hard-examples` | 从逐步错误挖 hard example（Phase 10.7） |

一次 2 轮实测（tiny 模型、16 场景/轮）：

```text
round 1: 教师完成率=1.00  loss=1.738  学生工具准确率=0.0   错题=7
round 2: 错题回灌=7       loss=0.062  学生工具准确率=1.0   有效动作率=1.0
```

### 可替换点

| 角色 | 当前实现 | 可替换为 |
|---|---|---|
| Teacher | `RuleTeacher`（规则） | `LLMTeacher`（已接入，见 Phase 10）、`EnsembleTeacher`、人工专家 |
| 数据 | `ScenarioGenerator` 模板 | 真实机器采集、Docker 环境、多机混合 |
| 训练 | `BCTrainer` | DPO / PPO / GRPO（接口已隔离在 training/ 内） |
| 模型 | `TorchDecisionModel` | 任意实现 `decide()` 的模型 |

## 实现进度与后续迭代

**已实现 Phase 0–10**：协议层、环境采集、状态存储、插件框架、
Validator/Executor、Context Builder、决策接口 + Dummy 模型、集成 Agent Loop、
测试，以及完整的 **Teacher → Trajectory → Dataset → BC → Evaluation →
Hard Example 自改进闭环**；Phase 10 进一步接入 **LLM 教师**（`llm-check` /
`teacher-agreement`）、**真实机器只读闭环**（`run-real` / `real-eval`）、
**统一评测网格**（`ablation`：EXP-A/B/C × 多测试集）、**逐步混淆矩阵**
（`confusion`）与 **hard example 挖掘**（`mine-hard-examples`）。

Phase 10 的关键结论见 `runs/phase10_*.md`、`runs/finding_*.md`
（LLM 教师提示词修正、教师-学生同批步对照、GT 规程约定发现等）。

后续迭代方向：加大场景规模与模型容量训练 target/args 头、ONNX 导出加速、
RL 阶段（reset/step 训练环境复用 RuleRewardFunction）、更多插件
（写文件需 `write` 权限）。
