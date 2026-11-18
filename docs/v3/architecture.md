# OVIS v3 架构说明(阶段 1–2 实际实现)

日期:2026-10-25。与任务书 §2/§3 对照;写的是已实现的内容,未实现的标注阶段。

## 1. 技术栈决策与偏离记录

**已实现:纯 Rust、零外部 crate 依赖(std-only)。**

偏离任务书 §3.1 的地方与原因:

| 任务书建议 | 实际 | 原因 |
|---|---|---|
| serde + serde_json | 自写 `ovis-core::json`(BTreeMap 排序键 ⇒ 规范形输出) | 构建机离线,crates.io 不可达;本地缓存缺 `ryu`(serde_json 传递依赖)与 `subtle`(sha2 传递依赖),无法离线解析依赖图 |
| rand + ChaCha 家族 | 自写 `ovis-core::rng`:xoshiro256++,SplitMix64 播种,状态为 4×u64 可无损检查点 | 同上(rand/rand_chacha 不在缓存)。任务书对 RNG 的实质要求(固定种子可复现、状态可保存)满足;xoshiro256++ 非密码学原语,本项目不用作密码学 |
| rusqlite / SQLite | 目录式存储:`identity.json` + `checkpoints/chk-<tick>.json`(+`.sha256`)+ `current.json` + 追加式 `events.jsonl` + 目录锁 | 同上。canary 阶段单写进程、低写入量,文件方案满足身份校验/原子性/审计;若长期常驻世界需要并发控制队列再评估 |
| clap | 手写参数解析 | 同上 |
| tracing / criterion | 未引入 | 阶段 1 规模不需要;性能记录用 study 的 ticks/s |

离线约束的验证方式:`cargo build --workspace --offline` 通过;`Cargo.lock` 不含任何外部 crate。若未来恢复联网,引入依赖需在本文档记录理由。

## 2. crate 结构

```
ovis-v3/
  crates/
    ovis-core/       词汇类型(Observation/Action/Outcome/Prediction)+ json/sha256/rng/error
    ovis-world/      canary 世界引擎:隐藏映射、观测网关、结算、规则反转
    ovis-runtime/    OrganismRuntime::step 严格编排;预测器(uniform/counting);有界经历缓存
    ovis-store/      身份预检、原子检查点+SHA256、追加账本、孤儿隔离、目录锁、stop-file 控制
    ovis-experiment/ ExperimentConfig 解析(禁止 LLM/Transformer/backprop 标志)+ Session 每-tick 编排
    ovis-cli/        init / run / inspect / pause / study
```

依赖方向:core ← {world, runtime, store} ← {experiment} ← cli。world 与 runtime 互不依赖(观测/提案边界)。

## 3. 每 tick 编排(Session::tick,对应任务书 §2.2)

| 步 | 任务书 | 当前实现 | 阶段 |
|---|---|---|---|
| 1 | 接收观测 | `World::observe` 唯一构造 Observation(含噪声信号、可见能量) | ✓ |
| 2 | 编码输入 | 观测通道 argmax → `observed_signal` | ✓(恒等编码) |
| 3 | 神经 microsteps | 未实现 | 阶段 3 |
| 4 | latent state | 未实现 | 阶段 3+ |
| 5 | 记忆上下文 | 未实现(经历缓存仅追加) | 阶段 6 |
| 6 | 生成预测 | `Predictor::outcome_probabilities` 发布带序号预测 | ✓ |
| 7 | 上轮误差 | 评分在 16 步合并执行(见下) | ✓ |
| 8-9 | 需求/情绪 | 未实现 | 阶段 7 |
| 10-13 | 候选/价值/竞争 | 固定均匀效用 + softmax(个体 RNG)+ DecisionSummary 证据 | ✓(阶段 8 换效用) |
| 14 | 提交提案 | ActionProposal 带 prediction_refs | ✓ |
| 15 | 世界结算 | `World::execute` 重验证合法性,拒绝时零资源变化 | ✓ |
| 16 | 预测评分 | `observe_outcome`:Brier/log-loss 先于一切学习 | ✓ |
| 17 | 可塑性 | 未实现(预测器计数更新属统计基线,非神经可塑性) | 阶段 4 |
| 18 | 经历记忆 | 有界 VecDeque(max_experience) | ✓ |
| 19 | 慢速巩固 | 未实现 | 阶段 6 |
| 20 | 记账 | 每 tick 3+ 行账本(prediction/proposal/outcome[+world_event]) | ✓ |
| 21 | 检查点 | `checkpoint_every_world_ticks` 到期保存;Drop 兜底保存 | ✓ |
| 22 | tick 报告 | StepReport(数值与通道名,无主观断言) | ✓ |

顺序硬约束的落实:预测在提案内、结算前(类型上 `step` 不接触 Outcome);评分先于学习(`observe_outcome` 内顺序,有测试);规则反转仅入评估侧事件;账本 seq 单调,恢复走检查点 + 孤儿隔离,无双学习。

## 4. 持久化与恢复语义

- 身份:目录 `identity.json`(format/schema/rule_id/config_sha256);打开时只读验证后才允许任何写;含旧版数据库文件名或异物的目录直接拒绝。
- 检查点:tmp+rename 原子写,SHA256 边车,`current.json` 指针,保留最近 `keep_checkpoints`(默认 2,保留上一份好检查点的回滚性质)。
- 账本:追加式;打开时校验 seq 连续;恢复时超过检查点 `last_event_seq` 的行移入 `events-orphans-after-<seq>.jsonl`(证据保留、不重放)。
- 生命周期:正常 Drop 立即保存(停止/恢复无损);硬杀最多丢一个检查点间隔,锁文件残留由操作员按报错提示移除(测试用 `mem::forget` 模拟)。
- 停止控制:`ovis-v3 pause --dir W` 写 stop 文件,运行进程在下一个进度块前保存退出(替代信号处理,Windows/Linux 一致,无网络端口)。

## 5. 确定性与指纹

- 世界 RNG 与个体 RNG 分流(SHA256 派生);检查点保存双方 4×u64 状态(RNG 字以十进制字符串序列化,避开 i64 符号位)。
- 会话指纹 = 规范形 JSON(排序键、最短往返浮点)的 SHA256,含世界+个体全状态。
- 已验证:同种子两世界全等(指纹+账本哈希);60+40 恢复 == 100 直跑(指纹+账本逐字节相等)。
- f32/f64 运算顺序固定;无 HashMap 迭代进入状态。

## 6. 测试清单(60 项,cargo test --workspace 全绿)

- core:JSON 往返/转义/代理对/畸形拒绝/嵌套上限/规范形;SHA-256 官方向量+分块;RNG 复现/状态往返/无偏界;Brier/log-loss 数学。
- world:同种子复现;观测键白名单;仅映射不同的两世界信号流相同而结果不同(隔离);规则反转仅事后可见;非法/过期提案拒绝且零成本;快照往返;能量下限。
- runtime:预测先行+双重结算错误;tick 匹配;同种子同选择;快照往返;经历上限;counting 学习可分离流。
- store:旧库拒绝(文件未被改动);异物拒绝;身份不匹配零写入;检查点往返+篡改拒绝;孤儿隔离;seq 缺口致命;stop-file 往返。
- experiment(集成):全等确定性;恢复等价;硬杀隔离后重建;错误配置拒绝;检查点节奏与保留;规则反转入账本;账本键白名单。

## 7. 脉冲神经内核(阶段 3,已实现,不含学习)

`ovis-brain` crate:自适应 LIF + 稀疏 CSR 连接,严格顺序更新(传播→积分/泄露→阈值适应→发放/重置→迹更新)。

- 规模:默认 256 神经元(80% 兴奋性按索引前缀),连接概率 0.02,权重初始化 |w|∈[0.05,0.5],硬界 [-1,1],`max_synapses` 20000,超出即报错。
- 确定性:衰减系数是配置一等公民(不运行时调 `exp`,避免跨平台 libm 差异);全部 f32 加乘比较;固定神经元索引顺序;传输延迟固定 1 microstep。
- 归一化放电迹:`trace = trace*decay + spike*(1-decay)`,平衡值=每 microstep 放电概率,为阶段 4B 稳态目标(activity_target≈0.05)提供正确量纲。
- 快照:全状态(含 CSR 与 RNG)可序列化/恢复,指纹确定性;`validate_stability` 检查有限性与权重界。
- 测试(13):泄露、阈上发放、阈下静默、不应期待率上限、适应减速、零输入静默、随机输入有界且有限、固定种子逐位复现、快照往返轨迹一致、连接数/E-I 符号/CSR 完整性、成本计数复位。
- 基准(release,4 microsteps/tick,5% 神经元随机驱动):256 神经元 ~358k ticks/s、状态 ~26 KiB;512 神经元 ~175k ticks/s、~83 KiB。相对 8GB/512MB 预算余量巨大。
- 集成决策:内核暂独立于 OrganismRuntime;按任务书阶段 5 在引入 S/H/P/E/M 功能群体时一次性接入 tick 编排与检查点 schema,避免两次 schema 变更。

## 8. 局部可塑性与资格迹(阶段 4,已实现)

在内核上按计划 4A/4B/4C 落地,全部可消融:

- **`plasticity_mode` 四档**:`off` / `stdp_only`(脉冲时直接改权重)/ `predictive_error` / `modulated_trace`(后两者内核机制相同:资格迹累积,权重仅在门控事件变化;差异在阶段 5 运行时喂给门控的信号来源)。
- **成对 STDP(迹式)**:每神经元 pre/post 迹(`stdp_trace_decay`);post 发放 → 对其入边 LTP `a_plus·pre_trace[pre]`;pre 发放 → 对其出边 LTD `a_minus·post_trace[post]`。配对发生在发放确定的同 microstep,使用更新前的迹值,保持因果(同时刻不自配对)。
- **资格迹惰性衰减**:每边存 `(值, 最后写入 microstep)`,触碰时按 `decay^(now-ts)` 折算——不逐边扫描;`powi` 为纯乘法,平台确定。
- **第三因子门控 `apply_modulation(signal∈[-1,1])`**:仅门控模式;每次门控消耗其应用的资格迹(单次记入),信号由运行时从可见结果派生(阶段 5 接入),绝不来自评估器标签。
- **更新预算**:`plasticity_edge_budget_per_microstep` 硬上限,超出的触碰跳过并计数(每-tick 与终身两套计数器——曾发现 world_tick 误重置终身计数器的缺陷并修复)。
- **权重硬界 + 漂移账本**:每次变更裁剪到 `[weight_min, weight_max]`,累计 |Δw|、更新数、触碰数、跳过数进 `plasticity_stats()`。
- **入边 CSR 双索引**:同一平铺边数组的第二索引(~4 B/边,内存成本记账),完整性有测试(每边恰好出现一次,目标一致)。
- **4B 单因子稳态(默认关)**:每 `homeostasis_interval_microsteps` 用归一化放电迹(平衡值=每 microstep 放电概率)对每神经元阈值做 `base += α·(rate−target)`,界 [0.5×, 2×] 标称;开关可消融。

测试(新增 8 项,共 23):off 不动权重;stdp 强化因果输入且不动闲置边;门控模式无信号不动、有信号动、资格迹消费后不再动;惰性衰减与 `0.95^k` 精确一致;激进学习率下权重有界;预算上限被遵守且跳过计数;塑性流可复现(同种子权重向量逐位相等);稳态把过活跃拉向目标且阈值上升;快照 schema=2 强制。

**实现过程中记录的真实发现**:连续强驱动下,post 神经元因阈值适应变慢(2:1 乃至 16:1 发放),post-before-pre 的 LTD 会压过因果 LTP——这不是缺陷而是该参数化下的真实 STDP 行为;测试改为单脉冲/长间隔的干净因果体制(双 0.5 突触、25ms 间隔、阈值 0.9)。另发现超界权重(1.2 > weight_max)首次更新即被裁剪回落,证明硬界生效。

## 9. 预测编码与运行时集成(阶段 5–8,已实现)

- **功能群体布局**(ovis-brain):S(信号) | A(动作) | P(每通道 k 个读出神经元) | E+ | E− | H,连续索引区间;`predict_probe` 用"快照→前进→恢复"实现真只读候选评估(学习状态与终身账本计数器都保留);`apply_modulation_per_target` 按目标神经元的向量门控,门控为零的目标不动资格迹——误差只进 P 局部回路(有测试)。
- **SpikingBrain**(ovis-runtime):合成全长输入向量(S/A one-hot、P 偏置、E± 误差电流),P 迹归一化为概率(和<1e-6 回退均匀);`learn(errors)` 先带误差电流前馈一次(E 群体在带内编码误差、可观测),再对 P 目标施加误差门控。**关键修复**:发现并修复了"输入只注入一个 microstep"的缺陷——`forward` 现在把 tick 输入在每个 microstep 重新注入,此前 P 群体从不放电(预测恒为均匀回退)。
- **运行时集成**:OrganismRuntime 在 brain 存在时以脑为概率源;预测先发布后计分;`observe_outcome` 先评分再学习(计数路径或脑路径互斥);情绪唤醒度可在 influence_plasticity 时缩放误差门。快照/指纹含脑全状态;恢复等价测试覆盖脑模式。
- **阶段 6 有界重放**:每 interval tick 取最近 ≤8 条经历对脑重呈现(predict+learn),世界不动、账本计 replay 行;F 组消融开关。
- **阶段 7 需求/情绪**:DriveState(energy/novelty/competence,仅可见量);AffectState(valence/arousal/frustration/relief,逐维独立 α/β 与界,代码里显式无 threat/loss——世界无来源,不凭空制造);事件评价用通道/能量差/有界惊讶/连败,输出原因码;影响通道(行动效用偏置、塑性门缩放)各带开关(H 组消融)。
- **阶段 8 效用竞争**:u(a)=w_need·need·期望能量差 + w_novelty·新颖度 + w_affect·情绪偏置 − w_cost·可见成本;期望能量差来自观测到的 Gain/Loss 幅度 EMA(可见数据,非配置真值);utility 向量进 DecisionSummary 作可解释证据;softmax(个体 RNG)选择。测试证明学到的优势会重排效用序。
- **阶段 9(部分)**:证据账本硬上限 256 MiB(到限先存检查点再拒绝继续);`host::rss_kib()` Linux 读 /proc/self/statm,Windows 如实返回 None;budget 字段随检查点记录。

## 10. A–H 组实验与结果(阶段 10 冒烟)

定义与结果见 `docs/v3/experiment-protocol.md`;要点:计数基线强(Brier 0.03–0.11、能量收益 2–19×);SNN 各组未胜过均匀/计数基线且 E 组个别种子发散;重放与情绪影响在此规模无可测差异——全部如实记录于 limitations.md 的结论分级表。

## 11. 资源基线

canary 世界 2000 ticks × 6 组(study 实测,release,含 JSONL 账本落盘):约 2200–2500 ticks/s/世界。与 v2.4 Python 引擎(47 ticks/s,不同规则,不可比)记录在一起仅供参照;正式对比等 SNN 内核接入后按任务书 §8.9 做(纯内核 vs 混合路径)。
