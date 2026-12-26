# OVIS — 电子生命与持续学习实验

OVIS 在受资源约束的电子基质中研究「电子生命」：可遗传程序能否靠真实执行与选择压力留下谱系证据（旧线），以及非 Transformer 的脉冲神经网络能否通过与世界持续交互形成可迁移、可纠错的内部预测与行为（v3 线）。

仓库内含两条互相隔离、互不改写检查点的研究线。

## 两条线

| 线 | 位置 | 技术栈 | 状态 |
|---|---|---|---|
| 旧线 v1 / v2.x | `simulation/electronic/`（v1 基线）、`electronic_v2/`、`electronic_v23/`、`electronic_v24/` | Python 3.10 + SQLite，终端 TUI | 冻结、长期数据基线；规则见 `docs/electronic-*.md` |
| v3 EPSO | `ovis-v3/`（7 个 Rust crate） | Rust，**离线构建，零外部 crate 依赖** | 阶段 0–10 与两套基准已完成；总报告见 `docs/v3/final-report.md` |

v3 架构：感知 → 稀疏递归脉冲网络（LIF / STDP / 资格迹 / 误差门控）→ 预测编码群体（S/A/P/E±/H）→ 预测误差 → 有限记忆、需求/情绪与效用竞争。不使用 Transformer、不调用外部模型、不反向传播。

## 目录

| 路径 | 内容 |
|---|---|
| `simulation/electronic/` | v1 持久电子世界（权威旧线） |
| `simulation/electronic_v2/`、`electronic_v23/`、`electronic_v24/` | v2.2 / v2.3 / v2.4 隔离规则 |
| `simulation/tests/` | 旧线测试（解释器、持久化、TUI、谱系、规则隔离） |
| `ovis-v3/` | v3 Rust 工作区：`core / brain / world / runtime / store / experiment / cli` |
| `configs/v3/` | canary 与 Understanding Canary 配置 |
| `studies/v3/` | 逐 seed 指标、汇总与报告（原始账本可由命令重生成） |
| `docs/`、`docs/v3/` | 规则、设计、协议、限制、审计与最终报告 |
| `artifacts/` | 历史交付与校验记录 |
| `life/`、`ldm/`、`dataset_generator/`、`bridge/`、`soft_environment/` | 冻结或历史研究线 |

## 什么算证据

| 层级 | 可以声称 | 不能据此声称 |
|---|---|---|
| 人工基质 | 指令、任务、奖励、复制与资源上限已实现 | 机制是生命自己进化出来的 |
| 观察到的变异 | 子代代码与亲代不同 | 变化已经遗传或有用 |
| 遗传 | 变化进入真实子代并沿亲子/供体边延续 | 变化提高适应性 |
| 行为 | 某遗传字/模块实际执行并产生动作 | 行为由该变化单独造成 |
| 条件适应 | 多种子、对照中重复出现优势 | 优势适用于所有环境 |
| 开放式进化 | 长期持续产生新的可遗传功能与层次 | 多样性或一次优势本身就是开放进化 |

## 快速开始

**旧线（Python ≥3.10，`psutil>=5.9,<8`）**

```bash
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
python -B -m pytest -q -p no:cacheprovider          # 全量回归（约 1280 项）
python -B -m simulation.electronic_v24 tui \
  --world runs/electronic-v24/dev --config configs/electronic-v24/vm-canary.json
```

**v3（Rust，离线）**

```bash
cd ovis-v3
cargo test --workspace --offline                    # 120 项测试
cargo build --release --offline
./target/release/ovis-v3 ucanary preflight --config ../configs/v3/understanding-canary.json
./target/release/ovis-v3 ucanary study --config ../configs/v3/understanding-canary.json \
  --ticks 1500 --formal --output ../studies/v3/understanding-canary
```

v3 其他子命令：`init / run / inspect / pause / study`（canary A–H 组）与 `ucanary run|report|inspect`。宿主名等身份信息在导出与预检中以 `host-<hash>` 伪名记录。

## 当前结论（截至 2026-12）

- **旧线**：真实变异、遗传、实际执行、有限基质中的条件功能差异与跨检查点续跑已展示；**开放式进化尚未证明**。
- **v3 计数基线**：理解基准上的在线学习、线索反转后重学（约 229 tick）与行动选择消费预测均成立（`studies/v3/understanding-canary/`）。
- **v3 脉冲网络（SNN）**：`not-supported`——隔离条件下条件学习健康，真实路径多种子仍 ≈ uniform；三个开放问题（少样本、失准不动点、策略锁定）见 `docs/v3/understanding-canary-limitations.md`。
- **情绪 / 重放**：状态已实现并有测试，行为影响未测出。
- 目标 VM 跨平台验收：`not-tested`。

## 测试与隐私检查

```bash
cargo test --workspace --offline                   # v3
python -B -m pytest -q -p no:cacheprovider         # 旧线全量
python scripts/privacy-scan.py                     # 推送前隐私闸门（也挂为 .githooks/pre-push）
```

## 文档

- 旧线：`docs/electronic-life.md`、`docs/electronic-vm.md`、`docs/electronic-v24.md` 等
- v3：`docs/v3/final-report.md`（总报告）、`architecture.md`、`experiment-protocol.md`、`limitations.md`、`understanding-canary-*.md`、`pre-upload-audit.md`
- 历史计划：`digital-organism-plan.md`、`deep-research-report.md`

## 边界与限制

- `memory_words`、信用与 `cpu_slots` 是世界内逻辑账本，不是 OS 资源；解释器只跑固定、有界 opcode；世界服务不监听网络端口，不存储凭据。
- 电子个体不读取隐藏真值、未来随机数或评估器答案；预测先于结果发布，评分先于学习（有测试强制）。
- 不把「通过可操作测试」等同于理解、主观感受或意识。
- 失败记录与未完成事项见 `docs/v3/limitations.md` 与 `docs/v3/understanding-canary-limitations.md`。
