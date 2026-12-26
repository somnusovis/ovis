# OVIS v3.0 实施映射(阶段 0 审计交付物)

日期:2026-10-24。执行依据:`OVIS_non_transformer_electronic_life_execution_plan.md`(下称"任务书")与 `AGENTS.md` 用户修正。
本文只记录已核实的事实;未核实的推断单独标注。

## 1. 仓库现状

- 工作树 `<workspace>` **不是 git 仓库**(无 `.git/`)。因此"未提交改动"保护改用文件哈希清单实现(见 §4)。
- 主线为 Python 实现 + SQLite 持久化,终端 TUI,无 Web/HTTP/GUI,与用户运行约束一致。
- 旧研究线 `life/`(冻结)、`ldm/`、`dataset_generator/`、`bridge/`、`soft_environment/` 保留为历史基线。

### 1.1 主要模块实际路径(已核实)

| 职责 | 路径 | 说明 |
|---|---|---|
| v1 长期基线世界 | `simulation/electronic/` | core/runtime/storage/tui/observation/phenotype/assay |
| v2.2 基质 | `simulation/electronic_v2/` | 同构分包 |
| v2.3 片段连续性修复 | `simulation/electronic_v23/` | 同构分包 |
| v2.4 内部插字(最新) | `simulation/electronic_v24/` | core.py 2183 行,runtime.py 393 行,storage.py 538 行 |
| 测试 | `simulation/tests/`(29 文件)、`life/tests/`、`ldm/tests/` 等 | 完整命令见 §3 |
| 配置 | `configs/electronic*/<ver>/vm-canary.json` | JSON 配置体系(任务书 §3.1 允许沿用) |
| 研究/证据 | `studies/`、`artifacts/` | JSON 证据 + SHA256 |
| 文档 | `docs/electronic-*.md` | 7 份,含 v1 主线定义与 VM 验收记录 |

### 1.2 现有世界引擎关键路径(v2.4,作为模式参照)

- 每版本独立规则 ID:`simulation/electronic_v24/__init__.py` 定义 `RULE_VERSION="electronic-substrate-2.4"`、`SCHEMA_VERSION=3`、`STORE_FORMAT`。
- 权威状态:SQLite,单写进程。`RuntimeV2`(`runtime.py:72`)持有文件锁 `WorldLockV2`,控制请求走 SQLite `requests` 表,无网络端口。
- 身份校验:`StoreV2.__init__`(`storage.py:32`)在任何写动作前以只读连接验证 metadata 的 format/schema/rules 与 config_sha256;目录中存在他版本数据库文件名直接拒绝。
- tick 推进:`World.step()`(`core.py:1444`);快照/恢复带 schema 与规则校验(`core.py:2006/2032`);世界指纹 `fingerprint()`(`core.py:2170`)。
- 资源测量:`RuntimeV2.measure()` 用 psutil 记录 RSS/CPU/磁盘,超限进入 `guarded` 并保存。
- 每提交含检查点 + 事件 + 谱系边 + 指标,一事务写入;保留最近两份检查点。

## 2. v3 集成决策

**决策:新建独立 Rust 工作区 `ovis-v3/`,v3 canary 世界用 Rust 实现;不改写任何现有 Python 世界。**

理由(依据任务书 §3.1/§3.3):

1. 任务书首选 Rust 主体运行时;PyO3 批量桥接是为"现有复杂 Python 世界引擎继续当权威"准备的路径。
2. 阶段 2 要求的 canary 世界是全新的最小世界(信号—行动—结果 + 需求事件),不是 v24 世界;为它引入跨语言边界没有收益。v3 研究世界直接用 Rust 实现,消除每 tick 跨语言调用。
3. 现有 v1/v2.x Python 引擎保持权威不动:v3 不加载、不迁移、不重解释它们的检查点。若未来要把 v3 脑接入旧世界,届时按任务书 §3.3.3 以 PyO3 单批调用另行实现并单独验证——本轮不做,不声称兼容。
4. 旧世界数据库传入 v3 目录必须被拒绝(沿用 v24 的目录级拒绝模式)。

**Rust/Python 边界:** Rust = 世界、个体运行时、神经计算、存储、CLI;Python = 分析/绘图(`analysis/`),不参与运行时决策。

**补充(2026-10-25,实施时发现):** 构建机离线且 crates.io 不可达,本地 crate 缓存缺 serde_json 与 sha2 的关键传递依赖(ryu、subtle),rand/clap 亦不可得。因此 v3 实际采用**零外部依赖(std-only)**:自写 JSON 编解码(排序键规范形)、SHA-256(官方向量测试)、xoshiro256++ 可恢复 RNG(偏离任务书"例如 ChaCha"的示例,实质要求不变)。详见 `docs/v3/architecture.md` §1 的偏离记录表。`Cargo.lock` 仅含 6 个本地 crate,无任何外部依赖。

## 3. 基线测试与资源测量(实测)

### 3.1 回归基线

命令(README 约定,Windows 宿主):

```
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 \
python -B -m pytest -q -p no:cacheprovider
```

结果(2026-10-24,宿主机):**约 1280 项全部通过,pytest 退出码 0**。仅有的告警来自历史 LDM transformer 代码(`ldm/model/transformer.py:38`),与 v3 无关。完整日志:`studies/.v3-baseline-pytest-full.log`。

宿主机 Python 3.13.7;目标 VM 记录 Python 3.10.12。v3 运行时为 Rust 二进制,不依赖宿主 Python 版本;分析脚本需保持 3.10 兼容。

### 3.2 资源基线(代表性场景)

`analysis/host_baseline.py`:v2.4 规则、seed 20261023、`configs/electronic-v24/vm-canary.json`,纯内存世界 2000 tick:

| 指标 | 值(Windows 11,i7,Python 3.13.7) |
|---|---|
| wall 时间 | 42.46 s(≈47.1 ticks/s) |
| 进程 CPU | 37.52 s |
| RSS | 25.3 MB → 91.3 MB |
| 人口 | 16 → 252(区间 16–278) |

输出:`studies/v3-baseline/host-baseline.json`。此为 v2.4 Python 引擎的开发机基线;v3 的对照基准(纯 Rust 内核 vs 混合路径)在阶段 3+ 另测,不与此数字混用。

## 4. 旧数据保护策略(已执行)

- `studies/v3-baseline/source-sha256-20261024.json`:363 个源文件(9 个源码/配置/文档树 + 根文件)全量 SHA256。
- `studies/v3-baseline/data-manifest-20261024.json`:`runs/`、`data*`、`artifacts/` 共 1630 个文件的路径/大小/mtime(全量哈希约 2.5 GB,略去;世界数据库另有库内身份,打开时由 Store 自行校验)。
- v3 全部新文件只落在:`ovis-v3/`、`docs/v3/`、`configs/v3/`、`studies/v3-baseline/`、`studies/v3/`、`analysis/`。
- 任何阶段结束可重跑 `analysis/old_tree_manifest.py` 比对源码清单,证明旧树未被改动。

## 5. v3 → 旧仓库连接点映射

| 任务书概念 | v3 落点 | 参照的旧实现 |
|---|---|---|
| 规则 ID / schema 拒绝 | `ovis-core` 常量 + `ovis-store` 身份文件 | v24 `__init__.py` + `storage.py` 只读预检 |
| Observation/ActionProposal/Outcome | `ovis-core` 类型;唯一构造入口在世界网关 | v24 SENSE→execute→events 的显式化 |
| 每 tick 严格编排 | `ovis-runtime::OrganismRuntime::step` | v24 `World.step` 单入口 |
| 检查点/恢复/指纹 | `ovis-store`(JSON 检查点 + SHA256 + 原子替换 + 保留 N 份) | v24 checkpoints 表 + fingerprint |
| 事件账本 | `events.jsonl` 追加式 + 孤儿事件隔离 | v24 events 表 |
| 资源预算 | `ovis-core::budget` + 运行时软/硬预算 | v24 RSS/disk guard |
| 终端操作 | `ovis-cli`(init/run/inspect/report,纯 stdout;后续按需加无框架 ANSI TUI) | v24 tui.py(无重型框架) |

## 6. 已知缺口与风险

- 目标 VM(记录 `<vm-user>@<vm-host>`,Ubuntu 22.04.5/2vCPU/7.7GiB)**本轮未连接**;VM 上无 Rust 工具链记录。v3 部署路径(交叉编译或 VM 内构建)在进入 VM 验收前必须实测,当前不声称 VM 兼容。
- 宿主机为 Windows;文件锁/原子替换语义与 Linux 有差异,`ovis-store` 需两者都可测(本地 Windows 测试 + 目标 VM 复测)。
- 本映射基于对 v24/v1 的代码走读与 README/docs;未逐行审计 v2/v2.3 差异(它们与 v3 无交互)。

## 7. 阶段 0 验收自检

- [x] 仅审计未改动旧世界(哈希清单可复核)。
- [x] 基线测试可复现(命令 + 退出码 0 + 日志文件)。
- [x] 资源测量完成并落盘。
- [x] 世界权威状态位置已确认(SQLite,单写进程 + 文件锁)。
- [x] 新旧隔离策略已定义并开始执行(独立规则 ID `electronic-substrate-3.0-eps`)。
