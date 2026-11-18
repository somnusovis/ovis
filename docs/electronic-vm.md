# 第一轮电子生命 VM 实验

后续三世界持续观察与同tick对照见 [electronic-comparison.md](electronic-comparison.md)。

## 当前大型常驻生态

VM专用于实验后，新增两套大型生态A/B。每套容量1536个程序、32768逻辑内存字、
每tick最多12288条指令、8个资源分区；两套只改变随机种子，彼此不共享资源或程序。
每套进程CPU上限为单核80%，内存保护线768MB、systemd上限1GB，实验目录配额8GB。
旧世界继续作为基线，没有覆盖或重置。

```bash
cd ~/ovis-electronic-v1
# 中文TUI：大型生态A（主观察入口）
bash scripts/electronic.sh watch --world runs/electronic/vm-ecosystem-zh
# 大型生态B
bash scripts/electronic.sh watch --world runs/electronic/vm-ecosystem-zh-b
# 大型生态对照状态
~/venvs/ovis/bin/python -m simulation.electronic.observation \
  --study studies/high-capacity-zh --report
```

两套生态无固定结束时刻，SSH退出后继续。`q`只退出观察器；页面1–9和所有操作提示已汉化。
指令名称也显示为中文，但数据库中的opcode数值和规则版本不变，因此旧世界仍可复现。
中文全角字符按终端双列宽计算，适配80×24与推荐112×38。

第8页是断续运行状态：显示当前检查点、本进程起始tick、已推进tick、进程CPU累计和VM启动标识。
宿主关机或VM休眠期间世界不推进，墙钟空档只记入审计；下次VM启动后，已启用且`Linger=yes`的
systemd用户服务从SQLite中的程序、RNG、资源账本和谱系继续。实验进度以提交tick、累计CPU下限
和跨会话恢复为准，不要求电脑连续开机。

第9页把程序解释成电子体态：感知、计算、输出、预留、复制、复制环、分裂、控制和迁移模块的
有序骨架。它显示现存体态占比、每种体态包含的代码型、世代范围以及近期亲子体态跃迁。
不同算术opcode可以共享一个体态骨架，因此可区分“代码变化”和“执行架构改变”。

第7页显示最近谱系的选择证据，区分已结束生命周期与仍存活的右删失样本。主导程序相对
人工祖先的独立共同基质复测写入单独研究目录，不修改正在运行的世界：

```bash
~/venvs/ovis/bin/python scripts/electronic-assay.py \
  --world runs/electronic/vm-ecosystem-zh \
  --output studies/common-substrate-20261001/ecosystem-a
```

部署脚本为 `bash scripts/install-electronic-large.sh`。它保留既有数据库，服务更新时正常保存后恢复。
大型生态由 `ovis-electronic-large.service`、`ovis-electronic-large-b.service` 常驻，
`ovis-electronic-large-observe.timer` 每5分钟只读采样到 `studies/high-capacity-zh/`。

## 已有目标环境记录与当前边界

2026-09-24 记录：`<vm-user>@<vm-host>`，hostname `<host-name>`，Ubuntu 22.04.5，
2 vCPU，7.7 GiB RAM，78 GB 磁盘（当时剩余 63 GB），Python 3.10.12。
已有解释器：`~/venvs/ovis/bin/python`，已装 psutil。
原部署曾遇到系统 ensurepip/venv 缺失，因此本包优先复用已有解释器，不运行 apt 或重装 Torch。

2026-09-28 用户恢复 VM 连通后，已实际连接并复核：Ubuntu 22.04.5、2 vCPU、
7.71 GiB RAM，可用约 6.44 GiB，磁盘可用约 61.16 GiB，Python 3.10.12。
已迁入 `~/ovis-electronic-v1`，从源世界 tick 10768 恢复，检查点指纹完全一致。
25 项专项测试已在目标 VM 通过；跨系统继续执行指纹一致，真实 PTY 中的 TUI 控制也已验证。
用户服务 `ovis-electronic.service` 已启用；`Linger=yes`，断开 SSH 后继续运行。
后台进程实测 RSS 约 23–28 MB。完整证据在本地 `artifacts/electronic-v1/vm-*.json/xml`。
这些事实证明首轮迁移与恢复运行成立，不替代跨多个开机时段的长期进化研究。

## 部署新模式，不覆盖旧实验

把 `artifacts/electronic-v1/ovis-electronic-v1.zip` 复制到 VM，解压到新目录 `~/ovis-electronic-v1`。
包只含电子实验源码、脚本、配置、说明和测试；不含训练集、模型权重、网页或环境密码。

```bash
cd ~/ovis-electronic-v1
~/venvs/ovis/bin/python scripts/electronic-preflight.py > vm-preflight.json
bash scripts/electronic.sh --help
```

若已有解释器不同，设置 `OVIS_PYTHON=/实际路径/python`。
唯一运行时第三方依赖为 `psutil>=5.9,<8`；不要求 Torch、numpy、pydantic 或 TUI 框架。
测试额外需要 pytest。预检会报告真实 RAM、CPU、磁盘、Python 与 RSS，并以不足资源返回非零。

## 先决定延续哪个世界

延续开发机已经存在的世界：将 `experiment-export.zip` 解压到空目录 `runs/electronic/vm-first`。
不要只复制运行中的 `.sqlite3` 文件，WAL 可能尚未合并；使用实验自带 export 得到一致副本。

```bash
~/venvs/ovis/bin/python -m simulation.electronic inspect runs/electronic/vm-first/world.sqlite3
```

输出中的 fingerprint 必须等于导出 `manifest.json` 中的 fingerprint。
另开独立重复实验则使用新的空目录；目录就是实验身份，不覆盖旧世界。

## 终端观看与长期运行

```bash
# 直接运行 + 交互观察：q 保存并停机
bash scripts/electronic.sh tui --world runs/electronic/vm-first

# 后台服务方式：显式安装用户级 systemd 服务
bash scripts/install-electronic-service.sh

# 随时接入观察，q 只退出观察台
bash scripts/electronic.sh watch --world runs/electronic/vm-first

# 无交互的检查与控制
bash scripts/electronic.sh watch --once --page 5 --world runs/electronic/vm-first
bash scripts/electronic.sh control pause --world runs/electronic/vm-first
bash scripts/electronic.sh control resume --world runs/electronic/vm-first
bash scripts/electronic.sh control export --world runs/electronic/vm-first
```

TUI 全 ASCII，适配 SSH；推荐 112×38，80×24 也可用 `[/]` 滚动。
`1` 总览，`2` 程序，`3` 谱系，`4` 事件，`5` 资源，`6` 遗传证据。
程序页附带亲代序列对齐，显示插入/删除/替换；对齐并非历史变异操作的重建。
谱系页先显示所选存活程序最近 24 层祖先，再显示近期出生记录；用 `[/]` 滚动。
遗传证据页分析最近 2048 个出生记录，显示代码变化、产生子代、具有同码直接子代的亲代数量，
并列出可追溯的亲子编号。仍存活且尚未繁殖的个体不能判作不育；这些计数不是适应性分数。
`j/k` 选个体，空格暂停/继续，`+/-` 修改速度，`s` 保存，`e` 导出。
所有面板为已提交状态，1 Hz 刷新；实验默认 8 tick/s，刷新频率不改变世界规律。
运行服务没有自动结束 tick。全体灭绝时保存现场并停在 extinct，不自动添加新种子。

用户级服务能否在 SSH 注销后继续由 VM 的 linger 设置决定，可检查：

```bash
loginctl show-user "$USER" -p Linger
systemctl --user status ovis-electronic.service
journalctl --user -u ovis-electronic.service -n 30 --no-pager
```

需要跨注销持续运行时，由 VM 管理者设置该用户 linger 或使用现有常驻会话。
服务设置 `MemoryMax=384M` 与 `CPUQuota=50%`，应用自身在 RSS 256 MB / 实验目录 512 MB 暂停。
两者用途不同：应用保护尽可能保存状态，systemd 提供最后资源上限。

## VM 上的验收顺序

1. 保留 preflight JSON，核对实际 OS/Python/2 vCPU/内存/剩余磁盘。
2. `python -m pytest tests/test_electronic.py -q --junitxml=vm-tests.xml`。
3. 对迁移包提供的恢复样本运行 `scripts/electronic-verify.py --fixture fixtures/restore.json`，
   与 `fixtures/expected.json` 对照，证明同样的状态跨系统继续演化一致。
4. 启动持续世界，关闭并重新连接 TUI，确认时间继续而非重新播一遍。
5. 暂停并记录 tick/指纹，停止服务、重启，确认恢复；再继续运行。
6. 首次至少观察 30 分钟，随后跨多个正常开机时段累计；记录提交tick、进程CPU下限、RSS、数据增长、代数、可复制变异谱系与灭绝情况。无需为实验连续开机24小时。
   尚未真正运行满的时长不能在报告中写成通过。
7. 导出实验并保存 VM 报告。初轮可用性通过，不等于已经证明开放式进化。

停止：`systemctl --user stop ovis-electronic.service`。数据留在原目录。
撤销开机启动：`systemctl --user disable ovis-electronic.service`。不会删除实验。
