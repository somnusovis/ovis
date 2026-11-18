# Understanding Canary 报告(smoke)

生成时间由 manifest 固定的原始数据重算,不重跑模型。

## 组汇总(逐 seed 原始指标在 raw/metrics-*.json)

- **snn** (3 seeds): train 尾段 Brier 0.7080 / 成功率 0.5197;反转后 100t 成功率 0.5260、恢复段 Brier 0.7059;未见组合窗 Brier 0.6996(泛化差 -0.0084);后悔均值 0.4283;机制翻转尾段成功率 0.4648;净能量 -11.9332

## 说明

- cue_only / x_only 为手工设计的诊断参照(固定训练期信念,不学习),不是自发学习结果。
- oracle 参照(仅评估侧,不计成绩):完全信息下每 tick 期望净收益 = 0.9*gain + 0.1*loss(见 metrics 内 oracle_net_per_tick)。
- 证据分级与限制见 docs/v3/understanding-canary-limitations.md。
