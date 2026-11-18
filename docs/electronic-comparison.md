# VM 持续世界与随机种子对照

研究问题：相同规则、不同随机种子的独立世界，是否反复出现同一种主导程序？
观察变异谱系能否留下子代，以及同码子代是否继续繁殖。不预设程序必须增长或复杂化。

正式环境全部位于 VM `~/ovis-electronic-v1`。三个世界持续运行，没有24小时自动停止逻辑：

| 名称 | 目录 | 种子 |
|---|---|---|
| 原世界 | `runs/electronic/vm-first` | 20260928 |
| 对照7 | `runs/electronic/vm-seed-7` | 7 |
| 对照19 | `runs/electronic/vm-seed-19` | 19 |

对照配置直接继承原世界保存的配置，仅修改seed；都使用8 tick/s。
两个对照从人工种子程序开始，原世界连续运行、不重置。三个世界没有共享程序或资源池。
独立世界会重复消费VM资源；每个世界有应用内存/磁盘保护，两个新服务各限制25%单核CPU。

## VM 操作

```bash
cd ~/ovis-electronic-v1
# 查看最近一次对照报告；采样每5分钟更新
~/venvs/ovis/bin/python -m simulation.electronic.observation \
  --study studies/seed-comparison-20260929 --report

# 查看其中一个世界；q只退出观察器
bash scripts/electronic.sh watch --world runs/electronic/vm-seed-7
bash scripts/electronic.sh watch --world runs/electronic/vm-seed-19

systemctl --user list-timers ovis-electronic-observe.timer
journalctl --user -u ovis-electronic-observe.service -n 20 --no-pager

# 按最新已采样时刻生成详细阶段报告，不推进或修改世界
~/venvs/ovis/bin/python scripts/electronic-study-report.py \
  --study studies/seed-comparison-20260929
# 结果：研究目录中的 phase-report.md 和 phase-report-data.json
```

采样数据在 `studies/seed-comparison-20260929/observations.sqlite3`，最新结构化报告在 `latest.json`。
manifest固定观察对象和路径，改变对象需新建研究目录；配额128MB，达到时停止新增采样并报错，
不删除记录、不停止或重新播种世界。服务内存上限192MB，定时器不依赖SSH保持连接。
样本保留错误、非运行状态、无进展次数及最大采样间隔；不能用经过24小时替代连续运行证据。
当前告警与历史问题分别展示。超过10分钟的采样间隔、进程身份变化（PID与启动时间）、
时钟倒退与停滞会保留在历史摘要；进程变化本身不证明VM重启，需要日志佐证。
“同进程推进采样跨度”仅连接心跳新鲜、tick推进、相同进程且间隔不超过10分钟的样本。
它不是精确在线时长；整个缺口间隔被排除，也不能反过来当作精确停机时长。
提交tick推进可以跨宿主关机继续累计。新版运行时还记录单调的进程CPU秒数；观察器只累计同一
进程相邻样本间的CPU增长，因此是保守的实际计算下限，不把休眠墙钟计入实验强度。
读取旧报告时会重新检查时间，超过10分钟标为过期并返回非零退出码。
已经恢复的历史问题不会让每次正常采样都失败，但会一直保留在报告中。
阶段报告重建最多17个共同tick的主导程序轨迹，包含并列类型；有限时点之间的短暂变化可能未显示。

## 比较方法

- 每次记录全部现存程序类型、数量、世代、资源、检查点指纹和宿主采样时间。
- 以三个世界当前最小tick作为共同年龄，用完整出生/终止记录重建各自该tick结束时的种群。
  只比较相同规则（除seed外配置相同）的世界。展示并列最多的程序，不因排序隐藏并列。
- 遗传计数覆盖各世界本轮观察基线之后的所有带变化出生，不使用移动的2048出生窗口。
  记录繁殖、同码子代、同码子代再繁殖、存活但无子代、已终止且无子代。
  这些是以变异亲代为单位的计数，不是子代总数；存活者的生命周期尚不完整。
- 原世界起步更早，因此其观察窗口的遗传统计与新世界处于不同演化阶段，不能直接作因果比较。
  共同tick的种群比较也只说明三个seed的观察结果，不能证明普遍规律。

## 间歇式长期复查

VM开机期间每5分钟自动采样；宿主可正常关机或休眠，不要求连续运行。
复查检查提交tick、累计CPU下限、采样缺口、服务状态、资源增长、主导结构及变异谱系延续，
并保存阶段报告。墙钟24小时字段仅兼容已开始的旧研究，不再作为完成判据。
发现灭绝、资源保护、离线或采样异常会单独报告。报告完成后停止本次任务复查，世界和VM采样继续运行。

部署脚本：`bash scripts/install-electronic-comparison.sh`。已存在配置与目标不一致时拒绝覆盖。
原世界服务不被脚本重启。关闭对照需显式执行：

```bash
systemctl --user disable --now ovis-electronic-seed-7.service ovis-electronic-seed-19.service
systemctl --user disable --now ovis-electronic-observe.timer
```

上述关闭命令仅作操作说明，本轮没有执行；数据不会自动删除。
