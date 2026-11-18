# dataset_generator — LDM 训练数据生成系统

为"World State → Structured Decision"本地决策模型自动生成训练数据。
**不使用真实机器信息**：全部数据来自随机生成但逻辑自洽的 Synthetic World。

是 [`ldm/`](../ldm/README.md) 训练闭环的数据工厂：合成世界 → 任务计划 →
Ground Truth → 教师示范 → JSONL 数据集（供 `ldm-train train` 消费）。

## 快速开始

```bash
python -m dataset_generator.cli generate --episodes 20000 --output data_v2/   # 生成(80/10/10 切分)
python -m dataset_generator.cli generate --episodes 2000 --universe unseen \
       --output data_v2/unseen/                                               # 独立宇宙(防记忆)
python -m dataset_generator.cli validate --input data_v2/train.jsonl          # 校验(支持 hard_negative.jsonl)
python -m dataset_generator.cli stats    --input data_v2/train.jsonl          # 统计
```

> ⚠️ `validate` / `stats` 的输入是**普通 split 文件**；`hard_negative.jsonl`
> 用 `correct_decision` 键而非 `decision`，按 `decision` 读会得到空 dict。

## 目录结构

```text
dataset_generator/
├── schema.py              # Schema 层(复用 ldm.core.schemas 的 Task/Decision/ToolSpec;
│                          #   本包定义 Relation/SimObservation/TrajectoryRecord/HardNegativeRecord)
├── world/                 # 合成世界:entities(ID 分配)/ relations / state(隐藏世界 + KnownView)
├── tools/                 # 模拟工具:registry + filesystem/process/network/runtime(Decision+World → Observation)
├── generator/
│   ├── scenario.py        # Scenario Generator:应用栈/进程树/端口/用户/文件系统,含四个"宇宙"词表
│   ├── task.py            # Task Generator:goal×难度 计划 + 干扰 + 故障配置
│   ├── ground_truth.py    # GroundTruthEngine:直接从世界事实计算答案与参考动作链
│   ├── teacher.py         # Rule Teacher:执行 GT 链,target 必须从 Observation 推导;注入故障;收集 hard negative
│   ├── trajectory.py      # EpisodeBuilder:编排 + GT↔计划交叉校验 + 重放校验 + FINISH_DECISION 切片
│   └── sampler.py         # 采样分布与动态调整(规范 18 节)
├── validation/            # schema / consistency / dataset_validator(12 项检查)
├── export/jsonl.py        # JSONL 导出与统计
├── cli.py                 # generate / validate / stats 命令行
├── configs/generator.yaml # 默认配置
├── examples/example_episode.json  # 完整样例:隐藏世界 → 任务 → GT → 每步决策/观察/状态
└── tests/
```

## 数据格式（每行一个决策步骤）

```json
{
  "episode_id": "E000001", "step": 0,
  "task": {"goal": "FIND_PORT_OWNER", "parameters": {"port": 9000}},
  "state": {"entities": [...], "relations": [["proc:1068","opens","sock:12"], ...]},
  "context": {"difficulty": "medium", "train_role": "tool_selection", "history": [...]},
  "available_tools": [ {"tool_id": "...", "description": "...", "parameters": [...], "permissions": [...], "risk_level": "..."} ],
  "decision": {"action_type": "tool_call", "tool_id": "network.sockets", "target_id": null, "arguments": {}},
  "observation": {"tool_id": "network.sockets", "success": true, "data": {...}, "error": null},
  "next_state": {"added_entities": [...], "added_relations": [...]},
  "done": false
}
```

- `state` 是 agent 已观察到的世界（bootstrap + Observation 逐步揭示，只增不减）；
  `next_state` 是该步 Observation 带来的增量，下一行的 state = 当前行 state + next_state。
- 失败 Observation：`{"success": false, "data": null, "error": {"type": "permission_denied", "target_id": "..."}}`。
- 决策标签只有四个字段，不含任何自然语言推理。

## 任务与工具

**9 类任务 goal**：`LIST_DIRECTORY / FIND_FILE / READ_FILE / FIND_PROCESS /
FIND_PORT_OWNER / FIND_PROCESS_PORT / FIND_CONFIG / INSPECT_RUNTIME / TRACE_PROCESS`

**10 个受控工具**：`filesystem.list / filesystem.stat / filesystem.read /
process.list / process.inspect / network.sockets / network.interfaces /
runtime.list / service.list / finish`

**难度**：easy 1–2 次工具调用；medium 2–3 次（多级目录导航 / 用户判别）；
hard 4–8 次（死端检查、故障恢复、大文件分块读取）。

## 关键设计

- **标签来自 Ground Truth**：`GroundTruthEngine.solve(task, world)` 直接查询世界事实
  （如 port→socket→process 链）；教师每步 target 必须已被先前的 Observation 揭示，
  并与 GT 断言一致，不一致整集废弃。
- **结构干扰**（规范 14/15 节）：同名文件/同名进程/近似文件名/备份副本；端口归属与进程名刻意错开。
- **错误恢复**（规范 16 节）：permission_denied / file_not_found / process_not_found /
  timeout / invalid_target / 空结果 / 陈旧目录提示，轨迹完整记录失败与恢复。
- **防记忆**（规范 19 节）：不同宇宙使用**独立词表**（不同主机名/用户/应用/端口/路径）
  与**不重叠的 ID 区间**。当前共四个宇宙：

  | 宇宙 | 用途 | 实体 ID 区间 |
  |---|---|---|
  | `train` | train / valid split（默认） | train 100–4999 · valid 5000–6999 |
  | `test` | test split（默认） | 7000–9999 |
  | `unseen` | 全 split 使用同一独立宇宙（`--universe unseen`，Phase 9 Test B） | 20000–29999 |
  | `mine` | 预留独立宇宙（当前由测试覆盖） | 30000–39999 |

- **可替换教师**（规范 25 节）：`RuleTeacher.generate(...)` 返回 `EpisodeResult`；
  接入 LLM Teacher 只需实现同一接口，World/Tool/Schema 均不动
  （LLM 教师已在 `ldm` 侧接入，见 `ldm/README.md` Phase 10）。

> **GT 规程约定**：`ground_truth.py` 里的参考动作链包含若干**规程性**要求
> （定位目标后需 `filesystem.stat` 确认、读文件前先 list 目录、提示目录为空时
> 按固定搜索顺序继续、FIND_PORT_OWNER 逐个检查同名候选 `dead_end_inspect`）。
> 这些约定只存在于代码中，**外部 LLM 教师不可知**，评测时会把"走了合法捷径"
> 计为偏差。详见 `runs/finding_procedure_conventions.md`。

## 数据规模（当前）

| 数据集 | episodes | decision_steps | 说明 |
|---|---|---|---|
| `data/`（v1） | 20,000 | 82,852 | seed 20260919 |
| `data_v2/` | 20,001 | 81,273 | 补 `LIST_DIRECTORY` + `FIND_FILE.suffix`；train 16000 / valid 2000 / test 2001 |
| `data_v2/unseen/` | 2,000 | 7,598 | `--universe unseen`，seed 777001 |

## 与 ldm 包的关系

复用 `ldm.core.schemas`（Task/Decision/ToolSpec）与 `ldm.world.entity.Entity` 作为协议层；
不 import ldm 的运行时（采集器/真实工具/SQLite 状态库），生成器完全离线自包含。
