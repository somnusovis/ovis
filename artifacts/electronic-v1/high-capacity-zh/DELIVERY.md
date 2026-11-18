# VM 中文大型电子生命生态

正式环境：`/home/<vm-user>/ovis-electronic-v1`。原三个小型世界保留为基线；新增两套独立大型生态，
没有复制已有世界、共享资源或改写其数据库。

## 实验规模

每套大型生态有64个奠基程序、1536个活跃程序容量、32768逻辑内存字、
每tick最多12288条指令、8个资源分区。两套使用相同规则，种子分别为20260929和20260930。
服务以32 tick/s为目标；实际受计算吞吐和单进程CPU配额限制，不通过跳过指令伪造速度。

大型生态A：`runs/electronic/vm-ecosystem-zh`，服务 `ovis-electronic-large.service`。
大型生态B：`runs/electronic/vm-ecosystem-zh-b`，服务 `ovis-electronic-large-b.service`。
每套CPU上限为单核80%，应用内存保护线768MB、systemd上限1GB，目录配额8GB。
`ovis-electronic-large-observe.timer` 每5分钟只读采样到 `studies/high-capacity-zh/`。

## 中文TUI

```bash
cd ~/ovis-electronic-v1
bash scripts/electronic.sh watch --world runs/electronic/vm-ecosystem-zh
```

标题、状态、六个页面、指令名、事件、资源、遗传解释和操作提示均已汉化。
按1–6切换页面；空格暂停/继续；j/k选择程序；[/]滚动；q退出观察，世界继续。
中文全角字符按双列宽布局，实测80×24每行恰为80个终端单元。

## 实测验收

- 本机38项专项通过；实际VM Python3.10的38项专项通过。
- 真实PTY通过程序、资源、遗传、祖先路径、暂停、恢复、退出后继续运行。
- 大型生态B实际systemd重启：T6940→T6946，PID2860→2936；与直接连续计算的完整指纹完全一致。
- 5秒资源采样：整机CPU86.3%，两个vCPU分别85.5%和87.5%；大型A/B进程81.2%和82.9%。
  三个基线进程各约2–3%；可用内存6.39GiB。
- 数据库复核快照：A在T17536有996个活跃程序、97种类型、历史最深G77；
  B在T14344有1036个活跃程序、52种类型、历史最深G66。A/B进程RSS约31/30MB。
- 两个世界的检查点、祖先表和systemd连续日志交叉核对后代际单调推进；
  早先终端采集里出现的`G447`是控制序列粘连造成的显示误读，不是世界回滚或真实代际值。
- 五个世界服务与两个采样timer均active。源码包33个文件逐项SHA256匹配；
  `life/`冻结基线12个文件完全一致。

CPU、种群和类型均为时点采样，不是恒定值。高世代数不代表复杂度或适应性提高；
扩大基质只增加并行执行和变异探索机会。种子、指令集、资源经济仍由人工定义，
当前结果仍不证明开放式进化。

源码包：`artifacts/electronic-v1/ovis-electronic-v1.zip`，SHA256：
`a79c71fc75453ae6002aedea7b28b5fcd2e0aab7ef04f46ae231e21236b66920`。
