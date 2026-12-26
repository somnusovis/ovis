# OVIS 终端电子生命 · 首轮 VM 交付

已在真实 VM `<host-name>` 持续运行。入口：

2026-09-29 交付复查：一次 SSH 握手失败后重连成功，服务仍为 active，PID 4213。
世界已推进到 T42128，125 个活跃程序、25 种程序、最高现存世代 G111；RSS 27.81 MB，采样 CPU 4.5%。
原始终端快照：`vm-latest-world.txt`、`vm-latest-resources.txt`。这些是时点证据，不代表已完成长期稳定性验证。

```powershell
# 在 <workspace> 中运行；SSH 使用交互密码提示，不保存密码
.\scripts\watch-vm.ps1
```

或直接：

```bash
ssh -t <vm-user>@<vm-host> 'cd /home/<vm-user>/ovis-electronic-v1 && bash scripts/electronic.sh watch --world runs/electronic/vm-first'
```

`1–5` 切页，`j/k` 选个体，`[/]` 滚动，空格暂停/继续，`s` 保存，`e` 导出，`+/-` 改速度。
此入口为附加观察器，`q` 退出不会停止世界。

## 当前交付内容

- 原生受限指令程序实际执行、复制、变异，子代继承变异后的可执行结构。
- 执行额度、内存字、计算服务池有有限预算与资源账本；子代额度由亲代转移。
- 持续后台运行；无固定结束时刻，无自动灭绝补种。
- TUI 能查看程序/亲代差异、谱系、真实事件、种群趋势与真实宿主资源。
- 一笔 SQLite 事务保存检查点与事件；保留完整谱系，配额触发暂停。
- 用户级 systemd 服务已启用，`Linger=yes`，SSH 断开后持续运行。
- 无浏览器界面、无 HTTP 监听、无 GUI/TUI 框架，无 Torch 运行依赖。

## 实際上机结果

目标环境现场核验：Ubuntu 22.04.5，2 vCPU，7.71 GiB RAM，Python 3.10.12。
代码部署至 `/home/<vm-user>/ovis-electronic-v1`，世界目录 `runs/electronic/vm-first`。
服务：`ovis-electronic.service`；应用 RSS 预算 256 MB，systemd 上限 384 MB，CPU 上限半个核心。

迁移来源世界在 tick **10768** 保存；VM 导入后的完整指纹一致：

```
ee456fec6be3238437fb5d16035a73f98e74be89072996947753f9df55be2fae
```

采样 tick **13232**：125 个活跃程序，26 种现存程序，最深谱系 G44。
后台 RSS **23.1 MB**，采样 CPU **4.5%**，实验目录约 **6.81 MB**。
以上是时点采样，持续世界随后会变化；详见 `vm-live-state.json`。

## 验收证据

| 项目 | 结果 | 文件 |
|---|---|---|
| 本机最终六包全量回归（含电子模块 25 项） | 1214 / 0 失败 / 0 错误 / 0 跳过 | `full-regression-delivery-final.xml` |
| Linux/WSL 专项（加入导出配额测试前） | 24 项通过 | `linux-tests-final.xml` |
| 实际 Ubuntu VM 最终源码专项（含导出配额） | 25 项通过 | `vm-tests-delivery.xml` |
| Windows → 实际 VM 继续执行 | 完整指纹一致 | `vm-restore.json` |
| 真实 PTY 的 TUI 交互 | 程序页、资源页、暂停、继续、退出观察后推进均通过 | `vm-tui-smoke.json` |
| systemd 实际重启 | PID 4134 → 4155，T12056 → T12064，与连续运行指纹一致 | `vm-restart.json` |
| 资源保护与异常退出恢复 | 专项测试通过，旧控制请求不跨进程重放 | 专项 XML |
| 原 `life/` 基线 | 12 文件 sha256 完全一致 | 运行 `freeze.py verify` |

最终版本额外验证了导出暂存配额，数据库校验改为分块读取，避免大实验导出时把整份数据库加载进内存。
systemd 首次安装暴露了 WorkingDirectory 引号解析问题，已修正并加入 `systemd-analyze --user verify`；最终服务已运行。
原随机初始化 Brain 测试的断言错误已修正：随机输出 finish 时，非法输出计数应为 1。没有放宽运行时校验。
旧 dry-run 测试改用明确的小型预演预算，避免开发机实时空闲内存干扰“不产生启动副作用”的测试；生产预算保护未改。

断开 SSH 后再连接，世界已从 T15439 推进到 T15912，仍在运行；此时 RSS 27.81 MB，
134 个活跃程序，25 种程序，最深谱系 G50（现存最高 G49）。证据 `vm-reconnect-proof.json`。
VM 的 T15439 完整导出已取回本机并验证恢复指纹一致：`vm-world-checkpoint.zip`。

## 机制对照

独立离线验证，共 3 个种子 × 变异开/关 × 6000 tick。**这些诊断不是常驻世界的替代品。**

| seed | 变异 | 终点活跃 | 最深世代 | 现存类型 | 发生变异的出生 | 变异后仍产生子代的个体 |
|---|---|---|---|---|---|---|
| 7 | 关 | 119 | 27 | 1 | 0 | 0 |
| 7 | 开 | 114 | 28 | 12 | 230 | 28 |
| 19 | 关 | 123 | 22 | 1 | 0 | 0 |
| 19 | 开 | 126 | 28 | 18 | 180 | 14 |
| 20260928 | 关 | 122 | 24 | 1 | 0 | 0 |
| 20260928 | 开 | 124 | 31 | 19 | 196 | 24 |

数据与原始谱系数据库在 `mechanism-evidence.json`、`validation-worlds/`。
变异会消耗 RNG，不能把同 seed 两臂误称为完全相同外生请求流的配对因果实验。

## 交付边界

初始复制程序、指令集与算术服务经济由人工定义。已展示可遗传程序变化、资源竞争与代际延续；
尚未证明自发起源、开放式进化或普遍的适应性提高。24 小时目标 VM 稳定性仍须持续观察，未虚报为完成。
旧 LDM/生命层实验留作历史基线；新主线不以模拟碳基高级生命或取得 root 为终点。

源码迁移包：`ovis-electronic-v1.zip`，内含逐文件 SHA256 清单。目标 VM 初始环境未重装。
密码未写入代码、迁移包、配置或报告。
