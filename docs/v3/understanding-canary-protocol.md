# Understanding Canary 协议与预登记

日期:2026-10-25。正式运行前固定;运行后不得改阈值/去种子/改指标。

## 预登记项

- 正式种子(未参与任何调参;此前全部开发/冒烟只用 11/29/47 与小种子):
  `101, 103, 107, 109, 113, 127, 131, 137, 139, 149`(10 个)。
- 组:uniform / cue_only / x_only / counting / snn / snn_fixed(与冒烟完全同配置)。
- 阶段边界与全部世界参数:`configs/v3/understanding-canary.json`(SHA256 见 manifest)。
- 恢复阈值:预反转尾段(100 tick)Brier 均值 × 1.25;从反转 +50 起算,回看 50 tick 且窗内全部为转后数据。
- 泛化差定义:未见窗 [900,1100) Brier − 训练尾段 [500,600) Brier(窗口制,样本量数百);首访切片(n=3)仅诊断。
- 校准:5 等宽 P(Gain) 桶,行动 tick。
- 判定门槛(方向性,非"通过/失败"总分):
  U1 学习组 train 尾段 Brier < 0.667(uniform 锚);
  U2 cue_only 反转后成功率相对训练下降 > 0.15 且学习组恢复段 Brier < cue_only;
  U3 counting 泛化差 > x_only 泛化差(记忆化代价);
  U4 学习组后悔均值 < uniform;
  U5 各组报告翻转后适应(描述性)。

## 运行命令(成功输出特征)

```
ovis-v3/target/release/ovis-v3.exe ucanary preflight --config configs/v3/understanding-canary.json
# 输出含 "preflight ok (no data written)"
ovis-v3/target/release/ovis-v3.exe ucanary study --config configs/v3/understanding-canary.json \
  --ticks 1500 --output studies/v3/understanding-canary-smoke        # 冒烟
ovis-v3/target/release/ovis-v3.exe ucanary study --config configs/v3/understanding-canary.json \
  --ticks 1500 --formal --output studies/v3/understanding-canary     # 正式
# 每组一行,末行 "report: ...report.md"
ovis-v3/target/release/ovis-v3.exe ucanary report --output studies/v3/understanding-canary
# "report regenerated: ..." — 不重跑模型
ovis-v3/target/release/ovis-v3.exe ucanary inspect --output studies/v3/understanding-canary
# manifest + raw 清单 + 报告头
ovis-v3/target/release/ovis-v3.exe ucanary run --config ... --seed N --group G --ticks T --dir D
# 单种子诊断,保留世界目录
```

## 公平性落实

同一任务定义/边界/计费/观测格式;世界随机流动作无关(固定 5 抽/ tick,配对组面对同一 m/x/z/context/噪声,有测试);环境/个体/评估随机流分离(评估零随机);反事实在结算前采集、纯函数、副本结果仅入评估侧账本(指纹不变测试);oracle 仅解析上界;各组资源成本进账本(wall/ticks-per-s/探查/权重更新计数)。
