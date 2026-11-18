"""Generate an auditable phase report from the VM study; never alters worlds."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic.core import Op
from simulation.electronic.observation import population_at, current_alerts
from simulation.electronic.tui import genotype


def report(study):
    study = Path(study).resolve()
    latest = json.loads((study/'latest.json').read_text())
    manifest = json.loads((study/'manifest.json').read_text())
    stamp = datetime.fromtimestamp(latest['sampled_at'], timezone.utc).isoformat()
    supported = min((c.get('supported_span_seconds', 0) for c in latest['coverage'].values()), default=0) / 3600
    excluded = max((c.get('unobserved_gap_seconds', 0) for c in latest['coverage'].values()), default=0) / 3600
    lines = ['# OVIS VM 阶段观察报告', '',
             f"采样截止 UTC {stamp}；墙钟窗口 {latest['elapsed_hours']:.2f} / 24 小时。",
             f"各世界共同下限的已支持推进采样跨度为 {supported:.2f} 小时；被排除采样缺口最多 {excluded:.2f} 小时。",
             '实验允许宿主关机和VM休眠；主要进度是已提交tick与累计CPU，墙钟24小时只保留为历史报告触发点。',
             '本报告不停止世界。', '',
             '## 采样与资源', '',
             '| 世界 | 样本数 | tick区间 | RSS范围 MB | CPU采样范围 % | 磁盘首末 MB |',
             '|---|---:|---|---|---|---|']
    summaries = {}
    with closing(sqlite3.connect((study/'observations.sqlite3').as_uri()+'?mode=ro', uri=True)) as db:
        for spec in manifest['worlds']:
            name = spec['name']
            count = 0
            first = last = None
            rss, cpu = [], []
            for row in db.execute('SELECT payload FROM samples WHERE name=? AND at<=? ORDER BY id',
                                  (name, latest['sampled_at'])):
                d = json.loads(row[0])
                if 'error' in d:
                    continue
                first = first or d
                last = d
                count += 1
                host = d['runtime'].get('host', {})
                if 'rss_mb' in host:
                    rss.append(host['rss_mb'])
                if 'cpu_percent' in host:
                    cpu.append(host['cpu_percent'])
            if not first:
                lines.append(f'| {name} | 0 | 无有效数据 | — | — | — |')
                continue
            summaries[name] = {'valid_samples': count, 'first_tick': first['tick'], 'last_tick': last['tick'],
                'rss_range': [min(rss), max(rss)] if rss else None,
                'cpu_range': [min(cpu), max(cpu)] if cpu else None}
            r = summaries[name]
            disk = [d['runtime'].get('host', {}).get('disk_mb', '?') for d in (first,last)]
            lines.append(f"| {name} | {count} | {first['tick']} → {last['tick']} | {r['rss_range']} | {r['cpu_range']} | {disk[0]} → {disk[1]} |")
    lines += ['', '采样点之间可能有未观测的波动；CPU不是整个区间的平均值。', '',
              '| 世界 | 最大采样间隔 秒 | 读取错误 | 非运行样本 | 停滞区间 |',
              '|---|---:|---:|---:|---:|']
    for name, c in latest['coverage'].items():
        lines.append(f"| {name} | {c['max_gap_seconds']} | {c['errors']} | {c['nonrunning_samples']} | {c['stalled_intervals']} |")
    lines += ['', '当前告警：' + ('；'.join(current_alerts(latest)) or '无'),
              '历史问题：' + ('；'.join(latest.get('historical_warnings', [])) or '无'), '',
              '| 世界 | 同进程推进采样跨度合计 小时 | 当前连续采样跨度 小时 | 被排除缺口 小时 | 进程变化次数 |',
              '|---|---:|---:|---:|---:|']
    for name,c in latest['coverage'].items():
        if 'supported_span_seconds' in c:
            lines.append(f"| {name} | {c['supported_span_seconds']/3600:.2f} | {c['current_supported_span_seconds']/3600:.2f} | {c['unobserved_gap_seconds']/3600:.2f} | {c['restart_intervals']} |")
    lines += ['', '| 世界 | 已提交tick推进 | 已验证进程CPU 小时 | 可验证会话数 |',
              '|---|---:|---:|---:|']
    for name,c in latest['coverage'].items():
        lines.append(f"| {name} | {c.get('committed_tick_progress', 0)} | {c.get('verified_cpu_seconds', 0)/3600:.3f} | {c.get('observed_sessions', 0)} |")
    lines += ['', '已提交tick可跨关机累计；已验证CPU仅累计同一进程两次采样间CPU计数器的增长，是保守下限。',
              '采样跨度仅连接心跳新鲜、同一进程且tick推进的相邻样本；不等于精确在线时长。',
              '超过10分钟的整个采样间隔被排除，缺口长度不等于实际停机时长；进程变化不单独证明VM重启。', '',
              '## 同年龄主导结构轨迹', '',
              '由完整出生/终止记录重建tick结束时的种群，不使用不同年龄的当前画面对比。',
              '仅列选定时点的最多类型，包含并列；不表示两采样点之间没有其他主导类型。', '']
    comp = latest['equal_tick_comparison']
    trajectory, codes = [], {}
    if comp:
        end = comp['tick']
        # At most 17 checkpoints, including the engineered starting state.
        ticks = sorted({0, end, *(int(end*i/16) for i in range(1,16))})
        lines += ['| tick | 世界 | 主导程序标识 | 数量/总数 | 占比 |', '|---:|---|---|---:|---:|']
        for tick in ticks:
            for spec in manifest['worlds']:
                groups = population_at(spec['directory'], tick)
                total = sum(g['count'] for g in groups)
                if not groups:
                    lines.append(f"| {tick} | {spec['name']} | 灭绝 | 0/0 | — |")
                for g in groups:
                    if g['count'] != groups[0]['count']:
                        break
                    key = genotype(g['code'])
                    codes[key] = ' '.join(Op(op).name for op in g['code'])
                    trajectory.append({'tick': tick, 'world': spec['name'], 'code': g['code'],
                                       'count': g['count'], 'total': total})
                    lines.append(f"| {tick} | {spec['name']} | {key} | {g['count']}/{total} | {g['count']/total:.1%} |")
        lines += ['', '程序内容：', '']
        lines += [f'- `{key}`：`{code}`' for key,code in codes.items()]
    else:
        lines += ['缺少完整且规则一致的世界数据，本次不进行同年龄比较。']
    lines += ['', '## 观察基线后的变异谱系', '',
              '| 世界 | 变化出生 | 已繁殖 | 有同码子代 | 同码子代已繁殖 | 存活无子代 | 已终止无子代 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name,d in latest['worlds'].items():
        e = d['mutants_since_baseline']
        lines.append(f"| {name} | {e['changed']} | {e['reproduced']} | {e['identical_child']} | {e['identical_child_reproduced']} | {e['alive_childless']} | {e['ended_childless']} |")
    lines += ['', '计数单位是变异亲代。同码子代继续繁殖是延续证据，不等于适应性提高。',
              '存活者的生命周期未结束；三个世界的观察基线处于不同演化阶段，不能直接比较繁殖率作为因果结论。', '',
              '## 解释边界', '',
              '三个随机种子只提供有限重复；种子程序、指令集与资源规则由人工定义。',
              '主导结构相同可以支持收敛观察，主导结构不同可以支持分化观察；二者都不能单独证明开放式进化。',
              '墙钟时长、已支持推进跨度、资源样本和采样连续性需一起审查，不能把经过24小时自动判为稳定性通过。']
    return '\n'.join(lines)+'\n', {'sampled_at': latest['sampled_at'], 'resources': summaries,
                                   'trajectory': trajectory, 'source': 'ancestry birth/death records'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    args = parser.parse_args()
    markdown, evidence = report(args.study)
    # Keep reports outside the monitored worlds; all world connections are read-only.
    output = args.study/'phase-report.md'
    temp = output.with_suffix('.md.tmp')
    temp.write_text(markdown, encoding='utf-8')
    temp.replace(output)
    (args.study/'phase-report-data.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    print(output)
