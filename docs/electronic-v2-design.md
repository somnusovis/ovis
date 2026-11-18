# OVIS 电子生命 v2：独立基质与接入设计

状态：实现契约草案，面向 `simulation/electronic_v2/`。本文不改变 v1 规则，也不把新增能力描述成已经观察到的进化结果。

## 1. 目标和边界

v2 要解决 v1 已经暴露出的主要限制：固定的单步算术服务、几乎无状态的个体、封闭式复制流程，以及个体之间缺少信息和资源关系。这些条件持续奖励短复制器，因而 v1 很容易收敛到六模块的局部吸引子。

v2 给电子生命增加以下可遗传、可组合能力：

- 私有数据带和带参数指令，使个体能保留跨 tick 状态并执行条件控制；
- 多步、时序性环境挑战，使单次“读取—运算—提交”不足以获得完整资源；
- 有成本、有容量和 TTL 的数据包，使通信、生产链、欺骗与寄生成为可能；
- 由程序控制的复制区间、复制目标和数据带复制，使复制结构本身能够变异；
- 可由生命活动维持的中间资源通道，使生态位的一部分来自其他生命的行为。

这些机制只扩大可演化空间。它们不会保证复杂度增长、智能、协作或开放式进化。种子、指令集、资源守恒规则、队列容量和环境挑战仍由设计者规定。

## 2. 与 v1 的硬隔离

v1 是正在运行的正式实验，必须保持字节级和行为级可复现。v2 不提供原地升级，也不自动翻译 v1 检查点。

| 项目 | v1 | v2 |
|---|---|---|
| Python 包 | `simulation.electronic` | `simulation.electronic_v2` |
| 规则标识 | `electronic-substrate-1` | `electronic-substrate-2.2` |
| 快照 schema | `1` | `2` |
| 数据库文件 | `world.sqlite3` | `world-v2.sqlite3` |
| 世界目录 | `runs/electronic/*` | `runs/electronic-v2/*` |
| VM 源码目录 | `/home/<vm-user>/ovis-electronic-v1` | `/home/<vm-user>/ovis-electronic-v2` |
| systemd 单元前缀 | `ovis-electronic*` | `ovis-electronic-v2*` |

隔离要求：

1. v2 存储打开数据库时必须检查 `format=ovis-electronic-v2`、schema 和规则标识；缺失或不匹配时直接拒绝。
2. v2 目录中若存在 v1 的 `world.sqlite3`，创建世界必须拒绝，而不是另建数据库后混用目录。
3. v2 不导入 v1 的 `core.py`、`storage.py`、`runtime.py` 或 `tui.py`。终端宽度等无状态小函数若要复用，应复制后单独测试，避免未来修改 v1。
4. 安装器只创建新的源目录、世界目录和服务单元；不能停止、重启、重写或清理任何 v1 世界。
5. v1 主导程序可以在以后通过明确的离线“实验材料转换”进入 v2 配对实验，但转换结果必须是新的 v2 世界，并记录转换器版本；它不是检查点迁移。

## 3. 最小代码布局与接口

第一阶段只需要以下文件：

```text
simulation/electronic_v2/
  __init__.py       # 只导出版本和稳定公共类型
  __main__.py       # run/tui/watch/control/inspect
  core.py           # 纯确定性基质，不读时间、文件、进程或终端
  storage.py        # v2 SQLite schema、事务检查点、谱系和控制队列
  runtime.py        # 节拍、资源保护、单写者锁、导出
  phenotype.py      # 静态体态和已观察行为的分层描述
  tui.py            # ANSI 中文 TUI；只读已提交状态
configs/electronic-v2/
  vm-canary.json
scripts/
  electronic-v2.sh
  electronic-v2.ps1
  build-electronic-v2-bundle.py
  electronic-v2-preflight.py
  electronic-v2-verify.py
  install-electronic-v2.sh
simulation/tests/
  test_electronic_v2.py
```

长期研究采样、共同基质复测和里程碑报告应在核心恢复契约稳定后增加，分别放入 `observation.py`、`assay.py` 与独立脚本。它们不能成为启动世界的依赖。

### 3.1 `core.py`

稳定入口：

```python
RULE_VERSION = "electronic-substrate-2.2"

class Config: ...
class Program: ...
class Packet: ...
class Event: ...

class World:
    programs: dict[int, Program]
    packet_queues: ...
    banks: ...
    def step(self) -> None: ...
    def execute(self, program: Program) -> None: ...
    def metrics(self) -> dict: ...
    def snapshot(self) -> dict: ...
    @classmethod
    def restore(cls, snapshot: dict) -> "World": ...
    def fingerprint(self) -> str: ...
```

基因组采用 16 位 word：高 8 位为 opcode，低 8 位为有符号参数。`encode(op, arg)` 与 `decode(word)` 是唯一编码入口。编码按 16 位规范化，解码把任意变异 word 确定映射到有效 opcode，并把低字节解释为 `-128..127`，保证 Windows 与 Linux 上的解释一致。

`Program` 的第一阶段公开状态至少包括：

- 身份与谱系：`id`、主亲代、代数、出生 tick、分区；
- 可遗传结构：`code`、私有 `tape`；
- 执行状态：`ip`、`acc`、`aux`、`data_head`、当前 `challenge`；
- 交互状态：有界 `inbox`；
- 复制状态：`copy_start`、`copy_end`、`copy_target`、`child_buffer`、`copy_written`、`copy_cursor`；
- 资源与观测计数：额度、执行数、有效服务数、收发包数、子代数及最近指令。

`Packet` 至少保存 `id`、`origin`、`sender`、`kind`、`payload`、`credit`、`ttl`、`created`、`hops` 与 `transforms`。所有队列都受配置容量约束；发送、转发、变换和丢弃都必须进入资源账本。

核心规则应满足：

- `step()` 的结果只依赖完整世界状态和保存的 RNG 状态，不依赖墙钟、线程顺序或 Python 哈希随机化；
- 调度顺序必须显式排序后再用世界 RNG 洗牌；新生个体下一 tick 才执行；
- 数据带、收件箱、包队列、未完成挑战和复制中间态都是世界状态，不能被当作缓存漏出快照；
- 资源只从明确的外部供给进入，或在个体、包、通道、损耗池之间转移；不得因分裂、收包或通道创建凭空增加；
- 队列满、TTL 到期、非法复制区间、额度耗尽和内存不足都有确定语义与事件；
- 变异作用于实际执行的子代 `code` 或可遗传 `tape`；关闭变异时必须是真实对照；
- 奖励不能查询基因型、体态标签、程序长度或人工角色。只有环境可验证的时序输出或实际资源转移产生收益。
- 基础复制是明示的人工基质操作：达到信用门槛和间隔的程序可以复制自身；出生事件与累计指标必须将其与程序指令控制的分裂区分。它不能被当作个体新进化出的复制指令。

### 3.2 `storage.py`

`StoreV2(directory)` 只操作 `world-v2.sqlite3`，提供：

```python
load_or_create(config: Config | None) -> tuple[World, bool]
save(world: World) -> None
history(limit: int = 180) -> list[dict]
individual(organism_id: int) -> dict | None
lineage(limit: int = 240) -> list[dict]
publish_runtime(data: dict) -> None
requests() -> list[tuple]
finish_request(request_id: int, status: str, result: str) -> None
export(destination: Path) -> Path
disk_bytes() -> int
close() -> None
```

建议最小表：

| 表 | 保留策略 | 用途 |
|---|---|---|
| `metadata` | 永久 | format、schema、规则、world UUID、配置哈希、运行状态 |
| `checkpoints` | 最近两份 | 完整快照、fingerprint、上一提交 fingerprint |
| `events` | 永久保留关键事件 | 出生、终止、通道形成/消失、资源保护、灭绝 |
| `ancestry` | 永久 | 出生时的代码、数据带摘要、体态、死亡与子代数 |
| `inheritance_edges` | 永久 | 主亲代、可选供体以及实际传入区间 |
| `metrics` | 近期高分辨率、历史稀疏 | 世界趋势 |
| `flow_samples` | 聚合后稀疏 | 通道、包种类、生产与消费流量 |
| `task_samples` | 聚合后稀疏 | 检查点窗口内任务开启、完成、失败、过期和收益 |
| `innovations` | 永久 | 第一次出现且满足定义的结构/功能候选，不作价值判断 |
| `controls` / `requests` | 审计 / 有界 | 操作记录和本地控制队列 |

逐包执行轨迹不能无限保存。活跃包和收件箱属于检查点；历史只保存按窗口聚合的资源流，以及少量导致繁殖、死亡或新通道事件的因果样本。压缩或稀疏化必须在同一事务中先写聚合记录和摘要，不能静默删除谱系及创新证据。

### 3.3 `runtime.py`

运行时继续采用单写者线程、OS 文件锁、SQLite 本地控制队列和 `psutil` 资源测量。公共控制仍为：

```text
pause  resume  snapshot  export  stop  speed
```

`q` 在附加观察器中只退出 TUI；拥有世界的 `tui` 模式才会保存并停止。资源保护暂停后保留可恢复检查点，不杀死种群或自动补种。恢复时取消旧进程未确认的请求。

v2 的默认保存间隔必须通过“崩溃最多丢失多少 tick”和写放大测试确定，不能照搬 v1 的 8 tick 后不测量。发布的运行状态继续包含 `committed_tick`、`started_tick`、`boot_id`、进程 CPU 秒、RSS、目录大小和配额。

### 3.4 `phenotype.py`

v2 需要把三种对象分开显示：

1. **遗传体态**：由代码模块顺序、复制区间策略和可遗传数据带摘要得到；
2. **执行表型**：由实际读取/写入、条件分支、收发包和资源变换统计得到；
3. **生态关系**：由有向资源/包流推断出的生产者、消费者、转发者或依赖关系。

角色名称只能是观察摘要，不能反馈进核心奖励。程序含有发送指令不等于它实际通信；只有已提交执行记录可以支持行为判断。

## 4. 检查点与恢复契约

每个 schema 2 快照至少包含：

- `schema`、`rules`、规范化后的完整配置和指令表摘要；
- tick、所有 ID 计数器、事件序号和 RNG 状态；实验 UUID 由存储层写入 `metadata`，不参与世界动力学；
- 所有活体的完整 `Program`，包括代码、数据带、寄存器、IP、挑战、收件箱和复制中间态；
- 所有分区资源池、可用通道、时序挑战状态、包队列与包 TTL；
- 能量/额度的累计进入、转移、消耗和丢失账本；
- 出生、死亡、变异、通信、通道和服务累计数；
- 最近用于 TUI 的有界事件窗口。

序列化使用排序键、稳定分隔符和有限数值；fingerprint 为规范 JSON 的 SHA256。一次 `save()` 必须在同一 SQLite 事务内写入检查点、该检查点之前的事件、谱系边、指标与聚合资源流。只有事务提交后的 tick 才能出现在观察器中。

恢复必须执行以下拒绝检查：

- format、schema、规则版本或指令表摘要不匹配；
- fingerprint 不匹配或 checkpoint 链断裂；
- 提供的配置与既有世界配置不同；
- 队列、内存、人口或资源守恒不变量被破坏；
- 数据库是 v1 文件，或同目录混有 v1 数据库。

需要固定的跨进程、跨操作系统恢复样本：在数据带写入一半、包正在传输、挑战进行中、子代复制未完成时保存，分别继续至少数百 tick，最终每 tick fingerprint 一致。

## 5. 命令行契约

```bash
# 创建或恢复独立 v2 世界
python -m simulation.electronic_v2 run \
  --world runs/electronic-v2/vm-canary \
  --config configs/electronic-v2/vm-canary.json

# 由当前进程拥有世界并打开 TUI
python -m simulation.electronic_v2 tui --world runs/electronic-v2/dev

# 附加只读观察；q 不停止世界
python -m simulation.electronic_v2 watch --world runs/electronic-v2/vm-canary
python -m simulation.electronic_v2 watch --once --page 9 \
  --world runs/electronic-v2/vm-canary

# 本地控制队列
python -m simulation.electronic_v2 control pause --world runs/electronic-v2/vm-canary
python -m simulation.electronic_v2 control resume --world runs/electronic-v2/vm-canary
python -m simulation.electronic_v2 control export --world runs/electronic-v2/vm-canary

# 只读校验，不推进世界
python -m simulation.electronic_v2 inspect \
  runs/electronic-v2/vm-canary/world-v2.sqlite3
```

`inspect` 至少输出规则/schema、world UUID、tick、fingerprint、资源守恒差额、队列占用、种群、代码型、遗传体态、最长谱系和配置。错误必须返回非零。

## 6. 中文 TUI：九页最小布局

TUI 继续使用 ANSI 和标准库，支持 SSH、80×24 与推荐 112×38，不引入 curses/浏览器/HTTP 服务。

| 键 | 页面 | 必须显示的证据 |
|---|---|---|
| `1` | 世界 | 已提交 tick、存活数、类型/体态、资源守恒、时序挑战、趋势 |
| `2` | 个体 | 带参数代码、IP/寄存器、私有数据带窗口、挑战和复制区间 |
| `3` | 谱系 | 主亲代、供体边、代码/数据带差异、连续繁殖链 |
| `4` | 资源 | 外部供给、内部中间资源、生产/消费/损耗、分区通道 |
| `5` | 通信 | 队列占用、包种类、TTL、发送/接收/转发及实际交换对 |
| `6` | 遗传 | 变异亲代、同结构子代、子代继续繁殖、存活右删失样本 |
| `7` | 生态 | 资源依赖边、完成生命周期的繁殖统计、共同基质结果占位 |
| `8` | 续跑 | 检查点、会话、提交 tick、CPU 秒、RSS、磁盘、保护状态 |
| `9` | 体态/创新 | 遗传体态、执行表型、生态关系、新候选及保持窗口 |

交互保持 `j/k` 选择个体、`[/]` 滚动、空格暂停/继续、`+/-` 调速、`s` 保存、`e` 导出、`q` 退出。页面中的“创新”只表示相对于种子和既往已提交历史首次满足预定义观察条件，不表示更先进或适应性更高。

## 7. 证据分级

报告必须明确分开：

1. **人工提供**：指令、数据带、包、通道和挑战规则；
2. **观察到变化**：代码、数据带、复制区间或交互统计不同；
3. **证明遗传**：变化被子代继承，且同结构子代继续繁殖；
4. **功能证据**：在同一基质复测或因果干预中，变化影响真实资源流或繁殖；
5. **生态证据**：一个谱系的资源或包对另一个谱系形成可重复依赖；
6. **持续创新证据**：新的遗传结构或生态关系跨多个里程碑出现并延续。

即使达到第 6 级，也只能报告该人工基质中的持续创新；有限种子和有限时间仍不足以断言开放式进化。

## 8. 测试门槛

在进入 VM 前至少通过：

- 参数指令的编码/解码、有符号边界和非法 opcode；
- 数据带跨 tick 工作、随子代继承，并能在关闭变异时精确复制；
- 条件控制确实依赖运行状态，时序挑战不能由单次无状态提交获得完整收益；
- 包的发送、接收、转发、TTL、队列满与成本守恒；
- 程序控制的复制区间能产生可执行子代，非法区间不能绕过内存和额度限制；
- 每 tick 人口、内存、CPU 槽、包数、队列和所有资源池均有界；
- 包传输、挑战和复制均处于中间态时，snapshot/restore 后逐 tick fingerprint 一致；
- 一次事务同时提交检查点、事件、谱系边和流量聚合；崩溃仅恢复最后提交状态；
- v2 明确拒绝 v1 数据库、错误规则、配置漂移和损坏 fingerprint；
- Reader/TUI 的所有页面只读，不推进 tick、不消耗 RNG，中文列宽正确；
- 暂停、恢复、导出、资源保护与重启请求审计；
- v1 `simulation/tests/test_electronic.py` 原样通过，`life/` SHA256 校验和六包回归在共享文件发生变化时通过。

## 9. VM 部署顺序

目标 VM 只有 2 vCPU、7.7 GiB RAM。现有五个 v1 世界和两个采样器必须保留，因此 v2 首次部署采用一套低配 canary，安装后服务默认不覆盖或复用任何 v1 路径。

1. 在开发机完成确定性、崩溃恢复、TUI 只读和 v1 回归。
2. 用 `build-electronic-v2-bundle.py` 构建独立 `ovis-electronic-v2.zip` 与 SHA256 清单；包中不包含 v1 世界、VM 密码或运行报告。
3. 解压到 `/home/<vm-user>/ovis-electronic-v2`，运行只读预检和测试。
4. 创建 `runs/electronic-v2/vm-canary`，安装 `ovis-electronic-v2-canary.service`，初始设置低 CPU 配额和独立磁盘配额。
5. 做保存—停止—恢复复核，比较 fingerprint；真实 PTY 检查九页和本地控制。
6. 先验证资源守恒、连续推进、检查点和可展示证据。只有 canary 稳定后才增加第二随机种子世界；不得通过减少 v1 数据完整性来腾出空间。
7. v2 研究目录使用 `studies/electronic-v2-*`，采样器只读 `world-v2.sqlite3`。不能把两代规则直接混为同一统计总体。

VM 关机或休眠期间不推进属于预期状态。v2 的进度同样按已提交 tick、累计进程 CPU、跨会话恢复和谱系延续衡量，不要求墙钟连续运行。

## 10. 第一阶段完成定义

完成不是“脚本运行十几秒”。第一阶段只有同时满足以下条件，才可进入正式 v2 长期实验：

- 独立 v2 世界能常驻、暂停、恢复、导出，并在 VM 重启后保持状态指纹；
- TUI 能看到活体代码、数据带、复制区间、包流、资源通道和亲代差异；
- 至少一条发生变化的代码或数据带结构被真实继承，且后代继续繁殖；
- 时序服务和包交换由程序实际执行，资源账本闭合；
- 观察器能区分工程种子、变异、遗传、功能、生态关系和创新候选；
- v1 世界、服务、数据库和规则没有被修改。

达到这些门槛只说明 v2 提供了研究更丰富电子生命的实验基质。最终会形成状态型计算体、生产者—消费者链、通信群落、寄生体，还是再次收敛为新的极简复制体，必须由长期运行和对照实验回答。
