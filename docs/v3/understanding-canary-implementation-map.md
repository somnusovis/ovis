# Understanding Canary 实施映射(阶段 0 交付物)

日期:2026-10-25。基线核验:cargo test 全绿(14 套件 / 120 项);A–H 结果 `studies/v3/canary-groups/results.jsonl` SHA256 `eb64af8f…`;`configs/v3/canary.json` SHA256 `9f2dbbb5…`;旧 Python 树 368 文件清单已复核(见 Gate E 记录)。CLI 真实参数经源码与 `--help` 核对(`study --config --ticks --seeds --groups --predictors --output`)。

## 职责映射(本轮新增/改动)

| 职责 | 位置 |
|---|---|
| 世界规则/变量/关卡 | `ovis-world/src/understanding.rs`(新;UConfig/UWorld/USnapshot/可见 tick 事实;13 项单元测试) |
| 阶段事件 | `WorldEvent` 扩展 CueReversal/ContextWindowOpen|Close/MechanismFlip(`ovis-world/src/world.rs`) |
| 诊断预测器 | `Predictor::Heuristic(HeuristicSpec)`(`ovis-runtime/src/predictor.rs`;cue/x 固定表,永不学习) |
| 场景分支 | `ExperimentConfig.scenario/uworld`(`ovis-experiment/src/config.rs`);规则 ID 按场景校验 |
| 双世界后端 | `WorldBackend` 枚举(`ovis-experiment/src/session.rs`):同一 tick 编排/评分/持久化代码路径 |
| 评估行 | Session tick:结算**前**采反事实备选(`uc_alternatives`),结算后写 `uc_tick`(可见量)与 `uc_eval`(后悔+m,评估侧)账本行 |
| CLI | `ovis-cli/src/ucanary.rs`(新):preflight/run/study/report/inspect;聚合为账本+冻结配置的纯函数,report 可从 raw 无模型重算 |
| 配置 | `configs/v3/understanding-canary.json`(brain 段逐字复制自 canary.json,零调参) |
| 测试 | `ovis-experiment/tests/understanding_contract.rs`(8 项:恢复等价/确定性/账本行/真值隔离/行为门/效用分化/诊断稳定性) |

## 时序保证

Session 每 tick:观测(固定 5 抽)→ runtime step(预测先发布,效用含只读探针)→ 账本 prediction/proposal → 反事实备选采集 → 世界结算 → 评分先于学习 → outcome/uc_tick/uc_eval/brain 行 → 检查点。隐藏 m 仅存在于 `UWorld` 私有字段与评估侧 `uc_eval`/`evaluator_m()`;可见行有 `"m"` 禁词测试。

## 本轮修过的真实缺陷(记录)

1. `success_prob_mismatch` 校验区间写反;2. 测试用 1.0 精度被上界拒绝(放宽容许完美精度);3. **energy_comfort 10 < energy_start 20 导致 energy_need≡0,效用期望项整体归零,计数组与 uniform 完全不可分**——改为 40;4. 聚合单遍解析时 uc_tick(在 outcome 之后写入)连接失败 → 两遍;5. 恢复判定的回看窗混入反转前数据 → 从 +50 起且窗内纯转后;6. **反事实在结算后调用,drawn 已复位 → 后悔恒 0** → 改为结算前采集。
