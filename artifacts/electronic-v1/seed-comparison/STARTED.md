# VM 24小时观察已启动

正式路径：`/home/<vm-user>/ovis-electronic-v1`。原世界 `vm-first` 保持原进程 PID4213。
新建独立世界 `vm-seed-7`（PID5299）、`vm-seed-19`（PID5300），仅seed与原配置不同。
三个世界均每秒8 tick，有独立资源池和数据库，无固定终止时刻。

VM定时器 `ovis-electronic-observe.timer` 每5分钟采样。采样结果：
`studies/seed-comparison-20260929/observations.sqlite3` 和 `latest.json`。
监测包含采样缺口、错误、离线/非运行、停滞；到24小时仍须审查这些证据，不能提前称稳定性通过。

在VM查看：

```bash
cd ~/ovis-electronic-v1
~/venvs/ovis/bin/python -m simulation.electronic.observation --study studies/seed-comparison-20260929 --report
bash scripts/electronic.sh watch --world runs/electronic/vm-seed-7
```

本机和实际VM各32项专项通过；life/冻结12文件校验一致。
初期资源采样：原世界26.77MB、seed-7为22.79MB、seed-19为22.64MB，总计约72.2MB。
采样服务首次后续运行成功，CPU耗时约65ms；不是长期性能上限。

同tick832的早期分化：

- 原世界历史种群：54/126为 `READ XOR EMIT RESERVE COPY DIVIDE RESTART`。
- seed-7：89/122为 `READ XOR EMIT RESERVE HOP COPY RESERVE READ DIVIDE RESTART`。
- seed-19：83/124仍为初始8指令程序。

不能据此提前断言最终收敛或不收敛。各世界均从完整出生/终止记录重建共同tick种群，
没有把原世界当前十万tick的群体与新世界数百tick的群体混作同年龄比较。
遗传统计从本轮各自基线起累计，因原世界处于更晚阶段，不作直接因果比较。

本任务已创建每小时复查 `ovis-vm-24`，正常且不足24小时保持安静，异常或满24小时报告。
报告完成后停用本次任务复查，VM世界和采样器继续运行。
完整方法与控制命令见 `docs/electronic-comparison.md`。
