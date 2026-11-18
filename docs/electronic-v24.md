# OVIS v2.4：基础复制时的内部插字

v2.4 是独立实验规则 `electronic-substrate-2.4`。v2.3 的人工基础复制只把新指令放在末尾跳转前，通常位于 `DIVIDE` 之后；这使 `RECV` 和 `EXCHANGE` 很难逐步进入“已预留子代缓冲区、尚未分裂”的执行窗口。v2.4 在基础复制触发结构变异时，从入口之后、旧末尾之前均匀选择一个插入地址。已有 `JZ`、`JNZ`、`JMP`、`COPY_LOOP` 的相对分支若因插入而改变目标，会重定位到原来的指令；从前一条指令顺序落入新字仍可发生。普通逐字突变、片段包、奖励、任务、程序化复制扩张等规则保持 v2.3 语义。

每次基础插字的精确地址写入 `BIRTH.inserted_at` 和独立 v2.4 数据库的 `ancestry.inserted_at`；中文 TUI 的个体和谱系页显示该地址。`inserted_words` 仅表示长度增加：程序化复制扩张没有已证实的随机插字来源，不能因长度增长就计作有效新代码。已有分支字因重定位而改变编码，`changes` 也不是逐字点突变数。只读的谱系追踪对已知地址逐字核对；执行、收益、繁殖分开计量，不能把共同出现当成因果证明。

v2.4 还收紧了两项证据与存储边界：扣除指令费用后额度已经耗尽的个体只完成取指尝试，不再把该地址计作实际执行；已有 `world-v24.sqlite3` 会先以只读方式核对格式、schema、规则和配置摘要，确认身份后才允许 WAL、建表或写入。TUI 的控制请求也核对这三项版本身份。

人为构造的两步单字插入测试在两个种子下把 `RECV`、`EXCHANGE` 依次置于 `RESERVE` 和 `COPY` 之间；真实发送的 `ADD` 片段进入后代并保有供体来源。该测试只验证规则的机械可达性，不代表自然创始世界自行走过这一路径。自然对照与局限见 `studies/electronic-v24-growth/placement-20261003.md`。

同起点 v2.3/v2.4 对照不是严格共享随机数的消融：v2.4 在第一次结构变异时额外抽取插入地址，此后随机流分叉。报告中的同种子差值描述两个完整规则的观察结果，不能单独归因于插入位置。

在 VM 新目录 `/home/<vm-user>/ovis-electronic-v24` 中运行：

```bash
bash scripts/install-electronic-v24.sh
bash scripts/electronic-v24.sh watch --world runs/electronic-v24/vm-canary
# q 只退出只读观察器；世界服务继续运行
```

v2.4 使用独立 `world-v24.sqlite3`、`run-v24.lock`、`ovis-electronic-v24-canary.service`；不加载 v1/v2/v2.3 数据库。服务限制 CPU 20%、内存 640 MiB 和世界磁盘 1024 MiB，不监听网络。逻辑信用、逻辑内存不等于每个个体的 OS 资源。两种子、有限 tick 的实验即使观察到遗传或繁殖差异，也不能保证未来产生高级生命，更不能证明开放式进化。
