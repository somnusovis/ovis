# OVIS v3 完成报告(任务书 §9 模板)

日期:2026-10-26。覆盖:执行计划阶段 0–10 + Understanding Canary 任务书 Gate A–E + SNN 修复战役(11 轮)。

## A. 仓库审计

- 旧线:`simulation/electronic/`(v1)、`electronic_v24/`(v2.4)冻结不动;全量 pytest 回归退出码 0(约 1280 项,基线日志 `studies/.v3-baseline-pytest-full.log`);v2.4 内存基线 47 ticks/s、RSS 91MB(`analysis/host_baseline.py`)。
- v3 新线:`ovis-v3/` 纯 Rust、离线、**零外部依赖**(自写 JSON/SHA-256/xoshiro256++),七 crate。
- 旧树保护:368 文件 SHA256 前后比对,**零改动、零删除**;全部新增文件位于 v3 区域(终验见 `studies/v3-baseline/source-sha256-20261025.json` 比对)。

## B. 架构落实

- 真实 `Observation → ActionProposal → Outcome` 路径:世界网关唯一构造观测、重验证提案、结算;预测在结算前发布并带序号;评分先于学习(测试强制)。
- 每 tick 严格编排 22 步(Session::tick);WorldBackend 双世界后端(canary/understanding)共享同一编排代码。
- 隐藏真值隔离:类型级 + 测试级(仅映射不同则信号流相同;账本键白名单;反事实纯函数、指纹不变)。
- 持久化:身份预检、原子检查点+SHA256、追加账本+孤儿隔离、目录锁、stop-file 控制;恢复等价(解析路径位级;脑路径 ε 漂移 2e-2 内,源已立案)。
- 脑:S/A/C/P/E±/H 功能群体、自适应 LIF、CSR 双索引、STDP/资格迹(惰性衰减)、第三因子门控(限设计投射)、竞争归一化(钳制+迭代)、稳态(可消融)、快照 schema 4。

## C. 测试

- `cargo test --workspace --offline`:**120 项全绿,0 失败**(14 套件:core 21 / brain 27+ / world 27 / runtime 21+ / store 7 / session 7 / understanding 8 / config 3)。
- 集成:确定性、恢复等价、硬杀隔离、身份拒绝、泄露隔离、行为门(counting>uniform、cue 崩溃、x_only 稳定)。

## D. 实验

**Canary A–H**(3 冒烟种子,`studies/v3/canary-groups/`):counting+Brier 0.03–0.11、能量收益 2–19×;SNN 未超基线;重放/情绪无差异。**H2/H3/H4 阴性,如实报告。**

**Understanding Canary U0–U5**(10 预登记种子,`studies/v3/understanding-canary/`,修复架构世代):
- 基准按设计工作:cue_only 训练最优(0.178)→反转崩溃(0.780);counting 反转后 229t 重学(0.308);泛化差 counting +0.140 > x_only +0.006(记忆化 vs 结构迁移可区分);学习组后悔 < uniform。
- **SNN 真实路径 ≈uniform(Brier 0.706,净 −16.3 vs −16.1)**;隔离条件下条件学习健康(份额方向正确、收敛向贝叶斯 0.78、动作分化)。

**SNN 修复战役 11 轮:16 个真缺陷定位修复**(硬编码脑尺寸、探针历史污染、H→P 无界门控、合取群体漏归一化等,全部有数据/测试背书;逐轮档案在 limitations.md)。剩余三个**研究性开放问题**(非 bug):少样本(每格 ~8 访问)、失准不动点(Brier 0.70 跨 lr 稳定)、策略锁定(探索-利用)。探索下限实验(ε=0.15)确认访问频率非约束,已回滚。

## E. 结论等级

| 能力 | 等级 |
|---|---|
| 在线可塑性 | 自动化测试 + 隔离实验观察 |
| 持续学习(解析路径) | 受控实验观察 + 多种子 |
| 持续学习(SNN) | 隔离:observed;真实路径:**not-supported** |
| 预测有效 | counting:多种子支持;SNN:not-supported |
| 记忆延续 | 自动化测试(位级/ε 级) |
| 情绪机制 | implemented + unit-tested;行为影响:not-supported |
| 重放收益 | not-supported |
| 个体化 | 自动化测试 |
| 资源可控 | 部分(账本硬上限;RSS 仅 Linux) |
| 主观意识 | 项目边界,不可证明 |

## F. 旧版安全

见 §A;A–H 结果与 canary.json 哈希未变;新旧数据零交叉。

## 未完成与风险

1. Ubuntu VM 验收 not-tested(无网络);Windows 结果不能替代。
2. SNN 三开放问题(少样本/不动点/锁定)——机制设计工作,非缺陷。
3. 阶段 2 场景二(关系/威胁)未实现;情绪行为差异待该场景。
4. 脑快照 ε 漂移源未定位(解析路径不受影响)。
5. 正式 seeds=10(计划允许的下限);统计检验为方向性,非显著性检验。
