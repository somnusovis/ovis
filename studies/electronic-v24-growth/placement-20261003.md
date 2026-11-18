# v2.3 / v2.4 插字位置与自发功能门槛同起点对照

复跑命令（开发机内存加速测定）：

```powershell
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'; python -B scripts/electronic-v24-placement-study.py --ticks 2000 --output studies/electronic-v24-growth/placement-20261003.json
```

两个规则用相同的 canary 参数、人工创始程序、突变开关和两个随机种子；
各跑独立的内存世界。v2.3 的基础复制插字总在旧终止指令前，位置由旧
亲代长度推断；v2.4 直接读取每条完整 BIRTH 事件的 `inserted_at`，
插入位置在旧程序内部。位置、精确字和后代追踪仅依据基础复制的已知
亲子路径；程序化分裂可能重排拷贝，故不把该路径中的相似字算成确证继承。

v2.4 在第一次结构变异时会额外抽取插入地址，之后随机流与 v2.3 分叉；
因此同起点种子的差值只比较完整规则结果，不能隔离为插入位置的因果效应。

| 种子 | 规则 | 末存活/峰值 | 后代出生（基础/程序） | 插字出生 | 插字位置数 | 曾执行插字的来源 | 确证保留后代 | 指令/后代出生 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 20261007 | electronic-substrate-2.3 | 265/287 | 2211（619/1592） | 11 | 3 | 11 | 1 | 1294.32474 |
| 20261007 | electronic-substrate-2.4 | 279/283 | 2259（619/1640） | 18 | 9 | 17 | 0 | 1278.113767 |
| 20261019 | electronic-substrate-2.3 | 139/165 | 2176（364/1812） | 5 | 1 | 4 | 0 | 946.623162 |
| 20261019 | electronic-substrate-2.4 | 134/165 | 2088（359/1729） | 7 | 5 | 7 | 4 | 961.592912 |

`插字位置数`是本次运行观察到的绝对地址种类数；逐地址频数、每次
插字的完整 BIRTH 事件、精确字及来源后代结局见 JSON。执行次数由
只读 `World.execute` 包装器只在扣费后仍可进入指令分派时记录，包含同 tick 死亡者；
`insertion_trace` 的保留深度只认逐代基础复制和地址上的同一编码字。

| 种子 | 规则 | 基因 SEND 执行/发送 | RECV 执行/可收基因/实收基因 | EXCHANGE 执行/双条件/成功 | 供体出生 |
|---:|---|---:|---:|---:|---:|
| 20261007 | electronic-substrate-2.3 | 53/53 | 0/0/0 | 2282/0/0 | 0 |
| 20261007 | electronic-substrate-2.4 | 61/61 | 0/0/0 | 2185/0/0 | 0 |
| 20261019 | electronic-substrate-2.3 | 21/21 | 7401/7/7 | 160/0/0 | 0 |
| 20261019 | electronic-substrate-2.4 | 19/19 | 3301/7/7 | 326/0/0 | 0 |

SEND/RECV/EXCHANGE 是分开的关口：发送事件含 FORWARD 转发，
`direct_send_succeeded` 仅计 SEND 指令本身；RECV 可收条件按执行前
收件箱和队列读取；EXCHANGE 双条件需同时持基因包及可写子代缓冲区。
成功片段交换仍须出现供体标记出生，才构成这条遗传路径的证据。

| 种子 | 规则 | 指令总数 | 发放/花费额度 | 人口 tick 积分 | 峰值逻辑字 | 宿主 CPU 秒 | 宿主峰值 RSS MiB（采样） |
|---:|---|---:|---:|---:|---:|---:|---:|
| 20261007 | electronic-substrate-2.3 | 2861752 | 110423.29/100160.44 | 358787 | 8074 | 11.891 | 29.4 |
| 20261007 | electronic-substrate-2.4 | 2887259 | 111034.70/101077.01 | 361992 | 8064 | 11.953 | 32.0 |
| 20261019 | electronic-substrate-2.3 | 2059852 | 77948.00/73455.33 | 258465 | 6199 | 9.891 | 32.1 |
| 20261019 | electronic-substrate-2.4 | 2007806 | 76104.00/71677.11 | 251900 | 6199 | 9.719 | 33.6 |

同起点种子 v2.4 减 v2.3（仅描述完整规则结果，不能归因于插入位置）：

| 种子 | 末存活差 | 后代出生差 | 指令总数差 | 额度花费差 | 人口 tick 积分差 |
|---:|---:|---:|---:|---:|---:|
| 20261007 | +14 | +48 | +25507 | +916.57 | +3205 |
| 20261019 | -5 | -88 | -52046 | -1778.22 | -6565 |

逻辑额度、逻辑字和执行槽不是各个个体的 OS 资源配额；
宿主 CPU 与 RSS 是运行本脚本时的进程测量，受主机负载及采样频率影响。
此加速测定不是 VM 上继续运行的持久世界，也不构成目标 VM 验证。

种子与任务奖励、基础复制规则均是工程设计。自然创始组中的变异和
逐代精确保留属于观察；有限种子、有限 tick 的增长或存活差异不能单独
证明插字带来适应性收益，更不能证明开放式进化。程序化分裂路径在本
跟踪器中未解；基因包发送或片段交换也不能代替含供体片段的出生。

世界总 `structural_births` 还包含程序化分裂导致的扩长；本表
`插字出生` 只计有确切位置的基础复制插字。

JSON 含完整配置、所有基础插字出生事件、来源结局和 500-tick 里程碑。
以下为全体 BIRTH 事件流 SHA256 及最终世界指纹：

| 种子 | 规则 | BIRTH 事件流 SHA256 | 世界指纹 |
|---:|---|---|---|
| 20261007 | electronic-substrate-2.3 | `ea2fa470d9507b550d420aaaa6b6de47c02fc9f47c6e824eb98121c009214c33` | `0edce61875d39091885bc98488aedd824071e7b4569d96d38d0dc64bfc5e9ef3` |
| 20261007 | electronic-substrate-2.4 | `4568cad715d72d4f702c254397e732c80c62742825d2fdf09996a47153ad6ada` | `5d7f42da1bbcbf5ccd52a06134b4cde177969285d36fdc4eeda56677921d773e` |
| 20261019 | electronic-substrate-2.3 | `31b8448a46ec54c05a06285b2acabf60235e352792c0f5ff21ef39f67e8f6f39` | `3841a682ac623b5ae297c5143a625bd5a3b5e7160fa76bc09567fcbc9805068b` |
| 20261019 | electronic-substrate-2.4 | `c8f8069780075961cece7144c6564633942dfd0634ac588c27af6c5bd99936db` | `512268e2cf10fe1ebb591f4fa5b39f9b3220b89dc76382d8a76f869120208063` |

源码与配置 SHA256：

- `scripts/electronic-v24-placement-study.py`：`82ad7ebcef6a068b9a115cb83ec113e1c819810e519c1d594cb84e33006ce7fa`
- `configs/electronic-v23/vm-canary.json`：`c94492064c0c1f0af699d49cfcb6094e9b2b7faf6ebc4fc89c11608aac37de9f`
- `configs/electronic-v24/vm-canary.json`：`c94492064c0c1f0af699d49cfcb6094e9b2b7faf6ebc4fc89c11608aac37de9f`
- `simulation/electronic_v23/core.py`：`305c8c163472a2469e8e9b4f104c97c29998368d249c761ec2d293c5b85a8565`
- `simulation/electronic_v23/insertion_trace.py`：`4fed1645c6cfacb919aaac11edc5e6bffe220375d46329ecd2ece92ff93a33f6`
- `simulation/electronic_v24/core.py`：`89ea49686a1b6e21a924de4580b919982e00408ce70541ba7cdbaa23eeaa955e`
- `simulation/electronic_v24/insertion_trace.py`：`1d57ebff1f2530e3b6ccf99c96ae6465ef7f313abc9a0dbbd3f20c6a9c2fdc45`
