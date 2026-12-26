# OVIS：持久电子生命与可遗传进化实验

OVIS 的主线目标是：在受资源约束的电子基质中，让可执行程序持续生存、获取资源、复制、发生可遗传变化，并用可复核的谱系和行为证据观察它们会形成什么电子体态。

这里的“生命”不以细胞、器官、神经网络、类人智能或碳基生物特征为模板。一个 OVIS 个体首先是一段会真正执行的遗传程序。它拥有自己的状态和资源，能够构造子代；变化后的代码由子代实际运行，并接受环境和其他个体造成的选择压力。

项目只提供终端界面，适合低内存 VM 和 SSH。没有 Web UI、HTTP 仪表盘、桌面 GUI，也不要求 GPU。世界没有默认结束 tick，电脑或 VM 可以正常关机；下次启动从已提交检查点继续。

## 当前状态

当前推荐实验规则是 `electronic-substrate-2.4`，实现位于 `simulation/electronic_v24/`。它在 v2.3 的可靠片段遗传基础上，解决了一个直接限制成长性的结构问题：过去新增指令几乎总落在程序末尾、`DIVIDE` 之后，很难逐步组成 `RESERVE → RECV → EXCHANGE → COPY → DIVIDE` 这样的有效繁殖模块。v2.4 允许基础复制把一个新字插入程序内部，并重定位已有分支的目标，使内部模块可以通过单步遗传变化逐渐形成。

`simulation/electronic/` 的 v1 持续世界仍是已积累长期数据的正式基线；v2.4 是最新的独立实验规则，不会原地替换或重解释这些世界。

这项改变扩大了可达的程序空间，但不保证更复杂、更高级或开放式的生命必然出现。基础复制、插字概率、初始种子、指令集、任务和资源规则仍由实验者设计。

目前同时保留以下规则与世界，版本之间不原地升级检查点：

| 版本 | 规则标识 | 主要用途 | 独立数据库 |
|---|---|---|---|
| v1 | `electronic-substrate-1` | 已运行的长期基线、大型中文生态、随机种子对照 | `world.sqlite3` |
| v2.2 | `electronic-substrate-2.2` | 私有带、跨期任务、包网络、可变复制与片段交换基线 | `world-v2.sqlite3` |
| v2.3 | `electronic-substrate-2.3` | 修复交换后的普通复制覆盖供体片段 | `world-v23.sqlite3` |
| v2.4 | `electronic-substrate-2.4` | 内部插字、精确插字位置谱系、严格的实际执行证据 | `world-v24.sqlite3` |

旧 `life/`、`ldm/`、模型实验、数据集和历史计划仍保留用于复现，不再定义电子生命主线。`life/` 视为冻结基线。

## 什么算证据

OVIS 有意把容易混淆的结论拆开。报告和 TUI 应始终使用下列层级：

| 层级 | 可以声称什么 | 不能据此声称什么 |
|---|---|---|
| 人工基质 | 指令、种子、任务、奖励、基础复制和资源上限已实现 | 这些机制是生命自己进化出来的 |
| 观察到的变异 | 子代代码或私有带与亲代不同 | 变化已经遗传或有用 |
| 遗传 | 变化进入真实子代，并沿已记录亲子/供体边延续 | 变化提高了适应性 |
| 行为 | 某个遗传字或模块实际获得执行机会，产生包、任务或复制动作 | 行为由该变化单独造成 |
| 条件适应证据 | 在声明的共同基质、多个种子和适当对照中重复出现繁殖或服务优势 | 优势适用于所有环境 |
| 开放式进化 | 需要长期、持续产生新的可遗传功能与组织层次，且不能由短期目标穷尽 | 多样性、收敛、复杂度、一次交换或一次优势本身就是开放式进化 |

项目目前已经展示真实变异、真实遗传、实际执行、有限基质中的条件功能差异，以及跨检查点继续运行。尚未证明开放式进化，也不承诺最终会产生高级生命。

## 电子个体

v2 系列个体由下列状态组成：

- 可遗传的 16 位指令序列。高 8 位选择 opcode，低 8 位是 `-128..127` 的参数；任意变异字都会确定地映射为合法指令。
- 可遗传的私有数据带，用于跨 tick 保存状态；它不是操作系统为个体分配的内存。
- 指令指针、两个 8 位寄存器和数据带头。
- 一个有界收件箱，以及可能正在构造的子代缓冲区。
- 复制起点、终点、写入位置、游标和逐槽来源记录。
- 执行额度、出生时刻、世代、亲代、片段供体、实际执行地址、控制流边、任务和通信计数。

创始程序由实验者编写，当前骨架是：

```text
SENSE XOR EMIT
SET_COPY_START SET_COPY_END SET_COPY_TARGET
RESERVE COPY COPY_LOOP DIVIDE JMP
```

程序执行 `SENSE` 获取环境请求，用算术或状态操作处理后由 `EMIT` 提交。只有环境校验成功且分区资源池有余额时才获得额度。每条指令和占用的逻辑字持续收费；额度耗尽的个体终止并释放资源。

复制不是一个标签。`RESERVE` 分配子代缓冲区，`COPY` 一次写入一个真实指令字，`COPY_LOOP` 决定复制循环，`DIVIDE` 只在缓冲完整、基因组长度有效、额度、人口和逻辑内存均允许时出生。子代随后执行自己的变化代码。

## 世界与选择压力

世界包含多个资源分区。各区按季节变化的权重产生六类任务：`XOR`、`ADD`、`NAND`、`FOLD3`、`DELAY_XOR` 和 `TAPE_XOR`。后两类跨 tick；`TAPE_XOR` 要求个体把中间结果写入私有带，寄存器被清空后再读出。

个体可以发送数据包和基因片段。包具有容量、TTL、信用、来源和转发历史。`RECV` 接收，数据包可被变换和转发；基因片段只有在 `EXCHANGE` 时同时遇到基因收件箱和可写子代缓冲区，才会进入子代构造。只有含供体字的完整子代成功出生，数据库才记录供体遗传边。

选择不通过一个全局 fitness 排名实现。程序必须在实际调度中获得额度、支付执行和内存成本、完成复制，并与其他个体竞争有限人口、逻辑内存、包队列和分区资源。

## v2.4 的成长性改进

v2.3 的基础结构变异只在旧末尾控制指令之前插入新字。创始复制器的 `DIVIDE` 位于末尾跳转之前，所以新字通常在分裂后才执行。自然对照虽然产生了基因包、`RECV` 和大量 `EXCHANGE` 执行，却没有在同一次交换时同时持有基因包和活子代缓冲区。

v2.4 在每次基础结构变异时：

1. 从旧地址 `1..n-1` 选择一个内部位置，保留入口地址 0 和旧末尾边界。
2. 插入一个随机、可遗传的 16 位指令字。
3. 对 `JZ`、`JNZ`、`JMP`、`COPY_LOOP` 重新计算相对参数，使已有显式分支仍到达原来的遗传指令。
4. 保留从前一地址顺序落入新字的路径，因此新增代码有机会真实执行。
5. 在 `BIRTH` 事件和 `ancestry.inserted_at` 中永久记录插入位置；中文 TUI 直接显示，不再靠长度或序列对齐猜测。
6. 只有扣除指令成本后仍进入 opcode 分派的地址才计为“已执行”；额度归零的取指尝试不再冒充行为证据。

两个独立种子的 2000 tick 同起点对照结果见 `studies/electronic-v24-growth/placement-20261003.md`。v2.4 在第一次结构变异时会额外抽取插入地址，此后随机流与 v2.3 分叉，因此差值描述完整规则结果，不能隔离为纯位置效应：

- 种子 20261007：v2.4 出现 18 次有精确位置的基础插字，分布在 9 个地址，17 个插字来源实际执行；本轮没有确认的逐代保留后代。
- 种子 20261019：v2.4 出现 7 次插字，分布在 5 个地址，7 个来源实际执行，产生 4 次精确保留后代；其中 2 个来源出现过已执行插字的繁殖携带者。
- 两个种子在 v2.4 自然创始组都尚未出现同时满足基因收件箱和子代缓冲区的成功交换，也没有供体出生。
- 人为两步机械验证可把 `RECV`、`EXCHANGE` 依次插入 `RESERVE` 与 `COPY` 之间；实际发送的 `ADD` 供体片段进入子代，并保留供体来源。它证明路径可达，不是自发演化证据。
- 两个种子的存活和出生变化方向不同，不能把内部插字宣称为已经适应性更优。

该研究 JSON 的 SHA256 为 `a1d6690c8b9ba0a8f0a54163775cea4ded745cb9e9f38a4fd6bc3f1c57e00a95`。JSON 内含完整配置、每次插字出生、来源结局、500-tick 里程碑、事件流摘要、世界指纹和源码摘要。

## 它可能进化成什么

在当前规则内，可遗传形态不是屏幕上的动物轮廓，而是程序的组织方式。可观察的变化包括：

- 指令模块的新增、丢失、重排和长度变化；
- 感知、运算、跨期记忆、条件控制、迁移、通信、片段供体和复制模块的不同组合；
- 私有带内容及其跨期使用策略；
- 不同复制区间、子代长度和供体片段位置；
- 个体间的数据流、片段流和资源依赖网络；
- 能长期繁殖的代码型、遗传体态和生态角色。

当前基因组上限为 96 个字，指令集固定为 33 个规范 opcode，个体不能创建新的解释器指令，也不能逃出有界解释器访问宿主文件、网络或进程。任务集合和基础资源入口是有限的。因此当前系统适合研究“有界电子基质内能否持续产生、执行并保留新结构”，还不足以回答无上限创新会走多远。

## 快速开始

最低运行环境是 Python 3.10 和 `psutil>=5.9,<8`。测试需要 pytest。核心世界和中文 TUI 不依赖 numpy、Torch 或重型 TUI 框架。

在 Windows PowerShell 中：

```powershell
cd <workspace>
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
python -B scripts/electronic-v24-preflight.py

# 当前进程拥有世界；q 会保存并停止这个本地世界
python -B -m simulation.electronic_v24 tui `
  --world runs/electronic-v24/dev `
  --config configs/electronic-v24/vm-canary.json
```

在 Ubuntu/VM 中：

```bash
cd ~/ovis-electronic-v24
~/venvs/ovis/bin/python -B scripts/electronic-v24-preflight.py

# 前台持续运行；没有默认结束 tick
bash scripts/electronic-v24.sh run \
  --world runs/electronic-v24/dev \
  --config configs/electronic-v24/vm-canary.json

# 或安装独立的用户级常驻 canary
bash scripts/install-electronic-v24.sh
```

安装器创建 `ovis-electronic-v24-canary.service`，使用独立目录 `runs/electronic-v24/vm-canary`，限制 `CPUQuota=20%`、`MemoryMax=640M`，应用内 RSS 上限 512 MiB、世界目录上限 1024 MiB。安装失败会撤销刚创建的 v2.4 服务单元；不会删除已产生的世界数据库，也不会触碰 v1/v2/v2.3 服务。

## 从 VM 直观看实验

进入 VM 后执行：

```bash
cd ~/ovis-electronic-v24
bash scripts/electronic-v24.sh watch \
  --world runs/electronic-v24/vm-canary
```

`watch` 是只读附加观察器，`q` 只退出画面，后台世界继续。若只想取一帧：

```bash
bash scripts/electronic-v24.sh watch --once --page 9 \
  --world runs/electronic-v24/vm-canary
```

九个页面分别显示：

| 页 | 内容 |
|---:|---|
| 1 | 世界人口、世代、代码型、资源、出生与任务趋势 |
| 2 | 个体代码、参数、实际执行次数、复制缓冲、亲代对齐和精确插字地址 |
| 3 | 主亲代路径、片段供体边、出生方式、插字位置和近期谱系 |
| 4 | 信用守恒、任务窗口、实际执行和资源收支 |
| 5 | 排队包、个体收件箱和真实通信事件 |
| 6 | 代码/私有带变化、繁殖与同码后代延续证据 |
| 7 | 个体间包流/片段流与已结束生命周期的繁殖表现 |
| 8 | 检查点、宿主 CPU/RSS/磁盘、跨会话状态和控制记录 |
| 9 | 遗传体态、实际执行表型、体态跃迁和创新候选 |

按键：`1–9` 换页，`j/k` 选择个体，`[/]` 滚动，空格暂停/继续，`+/-` 调速，`s` 立即保存，`e` 导出，`q` 退出观察器。控制请求经本地 SQLite 队列交给唯一写进程，没有网络控制端口。

命令行也可控制：

```bash
bash scripts/electronic-v24.sh control pause    --world runs/electronic-v24/vm-canary
bash scripts/electronic-v24.sh control resume   --world runs/electronic-v24/vm-canary
bash scripts/electronic-v24.sh control snapshot --world runs/electronic-v24/vm-canary
bash scripts/electronic-v24.sh control export   --world runs/electronic-v24/vm-canary
```

## 持久化与关机恢复

SQLite 是持续世界的权威状态。一次提交同时保存世界快照、RNG 状态、个体执行状态、包和缓冲区、事件、资源指标与谱系边。数据库保留最近两份完整检查点，长期保留出生、死亡、亲代、供体、控制和创新记录，并对高频指标做有界稀疏化。

v2.4 默认每 16 tick 提交一次；异常掉电最多损失尚未提交的窗口，正常暂停和停止会立即保存。恢复时校验格式、schema、规则、配置摘要和检查点 SHA256。现有数据库在任何建表、WAL 或写入动作之前先以只读方式验证身份；误命名或复制来的旧数据库会被拒绝而不修改。

宿主关机、VM 休眠和 SSH 断开期间，世界不推进，这是预期行为。研究进度按已提交 tick、累计进程 CPU 下限、跨会话谱系和检查点延续衡量，不要求连续开机 24 小时。灭绝后保存现场并停止推进，不自动补种。

## VM 布局

已使用的正式 VM 记录为 Ubuntu 22.04.5、2 vCPU、约 7.7 GiB RAM、78 GB 磁盘、Python 3.10.12，解释器 `~/venvs/ovis/bin/python`。部署或验收前必须再次实测，不能把这份记录当作当前状态。

| 目录 | 内容 |
|---|---|
| `/home/<vm-user>/ovis-electronic-v1` | v1 长期世界、种子对照和大型中文生态 |
| `/home/<vm-user>/ovis-electronic-v2` | v2.2 独立 canary |
| `/home/<vm-user>/ovis-electronic-v23` | v2.3 独立 canary 与片段功能研究 |
| `/home/<vm-user>/ovis-electronic-v24` | v2.4 独立 canary 与内部插字研究 |

版本目录、数据库、锁、systemd 单元、配置和导出均独立。新规则从空目录建立新世界；不得让新解释器加载旧版本检查点，也不得为部署新规则重置现有世界。

## 复现实验

v2.4 的两种子同起点对照：

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
python -B scripts/electronic-v24-placement-study.py `
  --ticks 2000 `
  --output studies/electronic-v24-growth/placement-20261003.json
```

v2.3 的真实片段构造和功能条件对照：

```powershell
python -B scripts/electronic-v23-functional-exchange.py `
  --seeds 20261007,20261019 `
  --ticks 2000 --natural-ticks 2000 `
  --output studies/electronic-v23-growth/functional-exchange-20261003.json
```

这些是一次性、内存内、可加速的诊断世界，用于比较机制；它们不会打开或修改 VM 持久世界，也不能代替长期实验。

## 测试与打包

Windows 上先固定 UTF-8，避免旧中文子进程测试受系统代码页影响：

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONDONTWRITEBYTECODE='1'

python -B -m pytest `
  simulation/tests/test_electronic_v2.py `
  simulation/tests/test_electronic_v2_growth.py `
  simulation/tests/test_electronic_v2_insertion_trace.py `
  simulation/tests/test_electronic_v2_ablation.py `
  simulation/tests/test_electronic_v23.py `
  simulation/tests/test_electronic_v23_functional.py `
  simulation/tests/test_electronic_v24.py `
  -q -p no:cacheprovider
```

构建 v2.4 可迁移包：

```powershell
python -B scripts/build-electronic-v24-bundle.py
```

输出为 `artifacts/electronic-v24/ovis-electronic-v24.zip` 和同名 `.sha256`。ZIP 内还有逐文件 `SHA256SUMS.json`。部署时先验证外层摘要，再解压到新的 VM 目录，在 VM 中运行测试和预检。

若修改了多个历史包共享的文件，应运行完整六包回归：

```powershell
python -B -m pytest -q -p no:cacheprovider
```

## 目录说明

| 路径 | 用途 |
|---|---|
| `simulation/electronic/` | v1 持久电子世界 |
| `simulation/electronic_v2/` | v2.2 独立基质 |
| `simulation/electronic_v23/` | v2.3 片段复制连续性修复 |
| `simulation/electronic_v24/` | v2.4 内部插字和精确谱系 |
| `simulation/tests/` | 解释器、持久化、TUI、谱系和规则隔离测试 |
| `configs/electronic*/` | 各版本不可混用的世界配置 |
| `scripts/electronic*.sh/.ps1` | 运行、观察、安装、预检、研究和打包入口 |
| `studies/` | 独立研究数据、JSON 证据和中文报告 |
| `artifacts/` | 可迁移 ZIP、SHA256、VM 验收输出 |
| `docs/` | 规则、VM、证据边界和版本设计说明 |
| `life/`、`ldm/`、`dataset_generator/` | 冻结或历史研究线，不是当前电子生命核心 |

## 资源与安全边界

- `memory_words`、信用和 `cpu_slots` 是世界内部的逻辑账本，不是每个个体的 OS 内存、金钱或 CPU 核。
- 宿主 RSS、CPU 时间、磁盘大小由运行时另行测量；达到保护阈值时世界进入 `guarded` 并保存，而不是静默丢数据。
- 解释器不执行个体提供的 Python、shell 或机器码；变异程序只能使用固定、有界 opcode。
- 世界服务没有网络监听。SSH 只用于用户进入 VM；凭据不写入项目、报告或安装包。
- TUI 的序列对齐是结构比较，不是自动推断的真实变异历史；只有事件中的插字位置、亲代边和供体边可作相应历史证据。
- 代码中存在某条指令只表示潜力；`ip_counts`、事件和资源变化才支持实际行为判断。

## 已知限制和下一步研究

当前最关键的问题已经从“供体片段会不会被复制覆盖”推进到“自然谱系能否逐步凑齐接收、交换和繁殖的时序”。v2.4 使内部单字插入可达，但两种子 2000 tick 尚未出现自发供体出生。

后续研究应优先验证：

- 自然谱系是否能跨多代保留 `RECV`、`EXCHANGE` 和复制模块的正确顺序；
- 有功能的新字能否长期繁殖，而不只是被执行一次；
- 私有带在共同基质和消融对照中是否产生跨期收益；
- 片段路由、收包、交换、供体出生和供体后代能否逐关重复跨越；
- 新电子体态能否在多个种子、多个资源季节中持续，而非短时多样性；
- 固定指令集、固定任务和基因组上限在何处成为开放式成长的硬上限。

## 进一步阅读

- `docs/electronic-life.md`：v1 主线定义、人工边界和电子体态
- `docs/electronic-vm.md`：VM 迁移、服务、恢复和验收
- `docs/electronic-comparison.md`：长期随机种子比较方法
- `docs/electronic-v2-design.md`：v2 基质和持久化设计契约
- `docs/electronic-v2.md`：v2.2 使用与证据说明
- `docs/electronic-v23.md`：v2.3 供体片段连续性与功能对照
- `docs/electronic-v24.md`：v2.4 内部插字规则和限制
- `studies/electronic-v24-growth/placement-20261003.md`：最新两种子配对结果

OVIS 的成果不是“脚本跑完了”，而是一个可恢复、可观察、可核验、能长期留下谱系证据的电子世界。看到变化只是起点；确认它被执行、遗传、繁殖并在对照中重复，才是这个项目真正关心的成长。
