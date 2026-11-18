# OVIS v2.4 VM 验收记录

2026-10-03 将独立规则 `electronic-substrate-2.4` 部署到
`/home/<vm-user>/ovis-electronic-v24`。v1、v2.2、v2.3 的源码目录、数据库、服务和
检查点没有被覆盖或重置。

迁移包 SHA256：
`b3d938b4fe480172a75268fe2c72e72049cc2745065a10485147f018b9fea0c6`。
ZIP 含 30 个清单条目，逐文件 SHA256 全部匹配。VM 上解压测试无压缩错误，
v2.4 专项测试 13 项全部通过；预检确认 Python 3.10.12、2 个逻辑 CPU、
总内存 7.709 GiB、当时可用 6.225 GiB、磁盘可用 54.786 GiB。

新服务为 `ovis-electronic-v24-canary.service`，独立使用
`runs/electronic-v24/vm-canary/world-v24.sqlite3`。systemd 限制为单核
20% CPU、640 MiB 内存；应用内限制为 512 MiB RSS 和 1024 MiB 世界目录。
验收样本中服务处于 `active/running`，RSS 33,574,912 字节，世界目录
9,298,297 字节，无意外重启。

受控重启前数据库提交到 T400；服务日志明确以 `resumed=True` 从 T409
恢复，重启后的首个检查样本推进到 T432。后续只读样本为 T2960：
存活 269、38 种代码型、78 种代码加私有带遗传型、23 种体态、最深 G49，
指纹
`e62c109524bbe82bcded3cc7a093dd695790135d619bcde388406f1fd3f621f7`。
这证明新 canary 能持久推进和从已提交检查点恢复，不证明开放式进化。

部署后逐项检查了原 v1 主世界、两个 v1 种子世界、两个大型 v1 生态、
v2.2 canary 和 v2.3 canary，七个旧服务均保持 `active`。

同起点双种子研究保存在
`studies/electronic-v24-growth/placement-20261003.json`，SHA256 为
`a1d6690c8b9ba0a8f0a54163775cea4ded745cb9e9f38a4fd6bc3f1c57e00a95`。
同种子差值不能隔离插入位置效应，因为 v2.4 第一次结构变异后随机流会分叉。
完整机器可读记录见同目录 JSON。
