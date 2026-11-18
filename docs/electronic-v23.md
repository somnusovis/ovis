# OVIS v2.3：片段交换后的复制连续性

v2.3 是与 v1、v2.2 数据库和服务完全分开的电子生命规则。它只改变一次成功
`EXCHANGE` 后的复制游标：供体片段占据子代缓冲区的当前前缀，后续 `COPY`
从前缀末端继续。原 v2.2 会从前缀起点再次复制并覆盖刚交换的供体代码。
若遗传程序执行 `SET_COPY_START`、`SET_COPY_END` 或 `SET_COPY_TARGET`，
游标仍可重置并有意覆写。片段包传输、信用奖励、任务、突变与基础复制规则
没有变更。新规则标识为 `electronic-substrate-2.3`，数据库为
`world-v23.sqlite3`；不会加载旧世界。

在 VM 的新项目目录 `/home/<vm-user>/ovis-electronic-v23` 中运行：

```bash
bash scripts/install-electronic-v23.sh
bash scripts/electronic-v23.sh watch --world runs/electronic-v23/vm-canary
# q 仅退出只读观察器，世界服务继续运行
```

服务 `ovis-electronic-v23-canary.service` 限 CPU 20%、内存 640 MiB，
世界有独立的 1024 MiB 磁盘保护。服务没有网络监听。原 v1/v2 世界保持运行。

两种子加速对照见
`studies/electronic-v23-growth/fragment-cursor-control-20261003.md`。带有人为
设置的发送者和接收者时，v2.3 出生子代携带准确供体片段，并能执行、
繁殖和传给后代；v2.2 的普通复制会抹除该片段。两组供体前缀在 2000 tick
前均消失，不能称为长期优势。无片段对照和自然创始对照用于识别规则分叉
及自发出现的界限。此处不保证高级电子生命或开放式进化。

进一步的功能对照见
`studies/electronic-v23-growth/functional-exchange-20261003.md`：用实际片段包
构造单字 `XOR→ADD` 子代，然后人为将等长代码放进两个固定任务区与原代码
竞争，另设中性参数和同码对照。两种子、两种编号分配下，ADD 代码在 ADD
需求区持续繁殖，XOR 代码在 XOR 需求区持续繁殖。这证明工程基质存在可测的
功能选择梯度，不能当作自发基因交换。正式配置的自然创始重跑中已发送及接收
基因包，但到 T2000 尚未出现“持有基因包且有子代缓冲区时执行交换”的重合；
下一阶段应解决代码组合与时序可达性。
