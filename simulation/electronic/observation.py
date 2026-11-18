"""Read-only multi-world observations; never advances or modifies a world."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from .core import Op
from .runtime import WorldLock

MAX_SAMPLE_GAP = 600  # two nominal sampling periods


def coverage_summary(rows):
    """Streaming audit of sampled intervals, not a claim of measured uptime."""
    result = dict(samples=0, max_gap_seconds=0, errors=0, nonrunning_samples=0,
                  stalled_intervals=0, restart_intervals=0, gap_intervals=0,
                  clock_reversals=0, unobserved_gap_seconds=0,
                  supported_span_seconds=0, current_supported_span_seconds=0,
                  longest_supported_span_seconds=0, committed_tick_progress=0,
                  verified_cpu_seconds=0, observed_sessions=0, incidents=[])
    previous = None
    for at, payload in rows:
        d = json.loads(payload)
        rt = d.get('runtime', {})
        healthy = ('error' not in d and rt.get('status') == 'running'
                   and -15 <= at-rt.get('heartbeat', 0) <= 15)
        session = (rt.get('pid'), rt.get('started_at'))
        known = all(x is not None for x in session)
        result['samples'] += 1
        result['errors'] += int('error' in d)
        result['nonrunning_samples'] += int(not healthy)
        if previous is None and healthy:
            result['observed_sessions'] = 1
        if previous:
            old_at, old, old_session, old_known, old_healthy = previous
            gap = at-old_at
            restarted = known and old_known and session != old_session
            old_tick, new_tick = old.get('tick'), d.get('tick')
            if isinstance(old_tick, int) and isinstance(new_tick, int) and new_tick >= old_tick:
                result['committed_tick_progress'] += new_tick-old_tick
            old_cpu = old.get('runtime', {}).get('host', {}).get('cpu_seconds')
            new_cpu = rt.get('host', {}).get('cpu_seconds')
            if (known and old_known and not restarted and 'error' not in old and 'error' not in d
                    and isinstance(old_cpu, (int, float)) and isinstance(new_cpu, (int, float))
                    and new_cpu >= old_cpu):
                result['verified_cpu_seconds'] += new_cpu-old_cpu
            stalled = gap >= 60 and d.get('tick') is not None and d.get('tick') == old.get('tick')
            reasons = []
            result['max_gap_seconds'] = max(result['max_gap_seconds'], gap)
            if gap > MAX_SAMPLE_GAP:
                result['gap_intervals'] += 1
                result['unobserved_gap_seconds'] += gap
                reasons.append('sampling_gap')
            if restarted:
                result['restart_intervals'] += 1
                reasons.append('process_changed')
            if gap < 0:
                result['clock_reversals'] += 1
                reasons.append('clock_reversed')
            if stalled:
                result['stalled_intervals'] += 1
                reasons.append('no_progress')
            supported = (0 < gap <= MAX_SAMPLE_GAP and healthy and old_healthy
                         and known and old_known and not restarted
                         and d.get('tick', -1) > old.get('tick', -1))
            if supported:
                result['supported_span_seconds'] += gap
                result['current_supported_span_seconds'] += gap
                result['longest_supported_span_seconds'] = max(result['longest_supported_span_seconds'],
                    result['current_supported_span_seconds'])
            else:
                result['current_supported_span_seconds'] = 0
            if healthy and (not old_healthy or gap <= 0 or gap > MAX_SAMPLE_GAP or restarted):
                result['observed_sessions'] += 1
            if reasons:
                result['incidents'].append({'from': old_at, 'to': at, 'seconds': gap,
                    'reasons': reasons, 'tick_before': old.get('tick'), 'tick_after': d.get('tick')})
                result['incidents'] = result['incidents'][-100:]
        previous = (at, d, session, known, healthy)
    for key in ('max_gap_seconds', 'unobserved_gap_seconds', 'supported_span_seconds',
                'current_supported_span_seconds', 'longest_supported_span_seconds',
                'verified_cpu_seconds'):
        result[key] = round(result[key], 1)
    return result


def current_alerts(report, now=None):
    alerts = list(report.get('alerts', []))
    age = (time.time() if now is None else now)-report['sampled_at']
    if age > MAX_SAMPLE_GAP:
        alerts.append(f'report stale: last sample {age:.0f} seconds ago')
    elif age < -15:
        alerts.append('report timestamp is in the future; check host clocks')
    return alerts


def connect_world(directory):
    return sqlite3.connect((Path(directory).resolve() / 'world.sqlite3').as_uri() + '?mode=ro',
                           uri=True, timeout=5)


def observe(directory, baseline=None):
    with closing(connect_world(directory)) as db:
        db.execute('BEGIN')
        row = db.execute('SELECT payload,fingerprint FROM checkpoints ORDER BY tick DESC LIMIT 1').fetchone()
        if row is None:
            raise ValueError('no checkpoint')
        w = json.loads(row[0])
        if hashlib.sha256(row[0].encode()).hexdigest() != row[1]:
            raise ValueError('checkpoint checksum mismatch')
        rt = db.execute("SELECT value FROM metadata WHERE key='runtime'").fetchone()
        runtime = json.loads(rt[0]) if rt else {}
        metrics = json.loads(db.execute('SELECT payload FROM metrics WHERE tick=?', (w['tick'],)).fetchone()[0])
        identity = {'config': w['config'], 'rules': w['rules']}
        end_id = w['next_id'] - 1
        if baseline and (identity != baseline['identity'] or w['tick'] < baseline['tick']):
            raise ValueError('world identity changed or checkpoint moved backwards')
        start_id = baseline['last_id'] if baseline else end_id
        # Include completed and still-living lifetimes. Child lookups use the
        # existing parent index; exact code equality is stronger than hash equality.
        counts = db.execute('''SELECT count(*),
            coalesce(sum(a.offspring>0),0),
            coalesce(sum(a.died IS NULL AND a.offspring=0),0),
            coalesce(sum(a.died IS NOT NULL AND a.offspring=0),0),
            coalesce(sum(EXISTS(SELECT 1 FROM ancestry c WHERE c.parent=a.id AND c.code=a.code)),0),
            coalesce(sum(EXISTS(SELECT 1 FROM ancestry c WHERE c.parent=a.id AND c.code=a.code AND c.offspring>0)),0)
            FROM ancestry a WHERE a.id>? AND a.id<=? AND a.changes>0''', (start_id, end_id)).fetchone()
        types = Counter(tuple(p['code']) for p in w['programs'])
        return {'tick': w['tick'], 'last_id': end_id, 'identity': identity,
                'fingerprint': row[1], 'metrics': metrics, 'runtime': runtime,
                'types': [{'code': list(code), 'count': count} for code, count in types.most_common()],
                'mutants_since_baseline': dict(zip(('changed', 'reproduced', 'alive_childless',
                    'ended_childless', 'identical_child', 'identical_child_reproduced'), counts))}


def population_at(directory, tick):
    """Ancestry birth/death times reconstruct the population after this tick."""
    with closing(connect_world(directory)) as db:
        db.execute('BEGIN')
        latest = db.execute('SELECT max(tick) FROM checkpoints').fetchone()[0]
        if latest is None or latest < tick:
            raise ValueError('requested comparison tick is not committed')
        rows = db.execute('''SELECT code,count(*) FROM ancestry
            WHERE born<=? AND (died IS NULL OR died>?)
            GROUP BY code ORDER BY count(*) DESC,code''', (tick, tick)).fetchall()
        return [{'code': json.loads(code), 'count': count} for code, count in rows]


def collect(study):
    study = Path(study).resolve()
    manifest = json.loads((study / 'manifest.json').read_text())
    worlds = manifest['worlds']
    if len({w['name'] for w in worlds}) != len(worlds) or not worlds:
        raise ValueError('world names must be unique and nonempty')
    if sum(p.stat().st_size for p in study.rglob('*') if p.is_file()) > 128 * 2**20:
        raise RuntimeError('observation quota 128 MB reached; worlds remain untouched')
    with closing(sqlite3.connect(study / 'observations.sqlite3')) as db:
        db.executescript('''CREATE TABLE IF NOT EXISTS baselines(name TEXT PRIMARY KEY,payload TEXT);
            CREATE TABLE IF NOT EXISTS samples(id INTEGER PRIMARY KEY,at REAL,name TEXT,payload TEXT);
            CREATE INDEX IF NOT EXISTS samples_name ON samples(name,id);
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT);''')
        encoded = json.dumps(manifest, sort_keys=True)
        saved = db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()
        if saved and saved[0] != encoded:
            raise ValueError('study manifest changed; use a new study directory')
        now = time.time()
        with db:
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('manifest',?)", (encoded,))
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('started_at',?)", (str(now),))
        started = float(db.execute("SELECT value FROM metadata WHERE key='started_at'").fetchone()[0])
        current, alerts = {}, []
        for spec in worlds:
            name = spec['name']
            try:
                row = db.execute('SELECT payload FROM baselines WHERE name=?', (name,)).fetchone()
                baseline = json.loads(row[0]) if row else None
                data = observe(spec['directory'], baseline)
                last = db.execute('SELECT payload,at FROM samples WHERE name=? ORDER BY id DESC LIMIT 1', (name,)).fetchone()
                if last and data['tick'] < json.loads(last[0]).get('tick', 0):
                    raise ValueError('tick regressed since last observation')
                rt = data['runtime']
                if rt.get('status') != 'running' or now - rt.get('heartbeat', 0) > 15:
                    alerts.append(name + ': offline or ' + rt.get('status', 'unknown'))
                if last and now-last[1] >= 60 and data['tick'] == json.loads(last[0]).get('tick'):
                    alerts.append(name + ': no committed progress since previous sample')
                with db:
                    db.execute('INSERT OR IGNORE INTO baselines VALUES (?,?)', (name, json.dumps(data)))
                current[name] = data
            except Exception as exc:
                data = {'error': str(exc)}
                alerts.append(name + ': ' + str(exc))
            with db:
                db.execute('INSERT INTO samples(at,name,payload) VALUES (?,?,?)', (now, name, json.dumps(data)))
        comparison = {}
        if len(current) == len(worlds):
            common_tick = min(d['tick'] for d in current.values())
            try:
                identities = [dict(d['identity']['config']) for d in current.values()]
                for cfg in identities:
                    cfg.pop('seed')
                if any(cfg != identities[0] for cfg in identities[1:]):
                    raise ValueError('world configurations differ beyond seed')
                if len({d['identity']['rules'] for d in current.values()}) != 1:
                    raise ValueError('world rules differ')
                comparison = {'tick': common_tick, 'populations': {
                    s['name']: population_at(s['directory'], common_tick) for s in worlds}}
            except Exception as exc:
                alerts.append('comparison: ' + str(exc))
        coverage = {}
        for spec in worlds:
            rows = db.execute('SELECT at,payload FROM samples WHERE name=? ORDER BY id', (spec['name'],))
            coverage[spec['name']] = coverage_summary(rows)
        historical_warnings = [f"{name}: gaps={c['gap_intervals']}, process changes={c['restart_intervals']}, "
            f"errors={c['errors']}, unhealthy samples={c['nonrunning_samples']}, stalls={c['stalled_intervals']}, "
            f"clock reversals={c['clock_reversals']}"
            for name,c in coverage.items() if any(c[k] for k in ('gap_intervals', 'restart_intervals',
                'errors', 'nonrunning_samples', 'stalled_intervals', 'clock_reversals'))]
        report = {'started_at': started, 'sampled_at': now, 'elapsed_hours': (now-started)/3600,
                  'target_hours': 24, 'window_elapsed': now-started >= 86400,
                  'worlds': current, 'equal_tick_comparison': comparison, 'coverage': coverage,
                  'alerts': alerts, 'historical_warnings': historical_warnings,
                  'progress_model': 'Committed ticks and process CPU deltas accumulate across intermittent VM sessions; wall gaps do not count as computation.',
                  'note': 'Supported spans connect healthy advancing samples in the same process; they are not measured uptime.'}
        pending = study / 'latest.json.tmp'
        pending.write_text(json.dumps(report, indent=2), encoding='utf-8')
        pending.replace(study / 'latest.json')
        return report


def text_report(report):
    lines = [f"OVIS 随机种子对照｜墙钟跨度 {report['elapsed_hours']:.2f} 小时（允许关机／休眠）",
             '世界               Tick     存活 类型  变化出生 已繁殖 同码子代']
    for name, d in report['worlds'].items():
        m, e = d['metrics'], d['mutants_since_baseline']
        lines.append(f"{name:17} {d['tick']:9} {m['alive']:6} {m['genotypes']:5} {e['changed']:8} {e['reproduced']:10} {e['identical_child']:15}")
    comp = report['equal_tick_comparison']
    if comp:
        lines += ['', f"相同 tick {comp['tick']} 的主导程序（显示并列）："]
        for name, groups in comp['populations'].items():
            total = sum(g['count'] for g in groups)
            for g in groups:
                if g['count'] != groups[0]['count']:
                    break
                code = ' '.join({'READ':'读取','XOR':'异或','ADD':'加法','NAND':'与非','EMIT':'提交',
                    'RESERVE':'预留','COPY':'复制','COPY_LOOP':'复制循环','DIVIDE':'分裂',
                    'RESTART':'重启','HOP':'迁移','SWAP':'交换','INC':'自增','IFZERO':'零跳过','NOP':'空操作'}[Op(op).name]
                    for op in g['code'])
                lines.append(f"{name}: {g['count']}/{total} {code}")
            if not groups:
                lines.append(name + '：已灭绝')
    lines += ['', '变化程序统计覆盖各世界观察基线之后的出生。',
              '存活且无子代的程序生命周期尚未结束；这些计数不是适应度。',
              '墙钟跨度不是计算时长；进度以提交tick、累计CPU下限和跨会话恢复证据衡量。',
              '当前告警：' + ('；'.join(current_alerts(report)) or '无'),
              '历史问题：' + ('；'.join(report.get('historical_warnings', [])) or '无')]
    for name,c in report['coverage'].items():
        if 'supported_span_seconds' in c:
            lines.append(f"{name}：符合条件的采样跨度合计={c['supported_span_seconds']/3600:.2f}小时，"
                         f"当前连续段={c['current_supported_span_seconds']/3600:.2f}小时；"
                         f"已排除缺口={c['unobserved_gap_seconds']/3600:.2f}小时；"
                         f"提交tick推进={c.get('committed_tick_progress', 0)}；"
                         f"验证CPU下限={c.get('verified_cpu_seconds', 0)/3600:.3f}小时")
    lines.append('采样跨度不是精确在线时间；缺口也不等于精确停机时间。')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--report', action='store_true', help='read the last report without sampling')
    args = p.parse_args()
    if args.report:
        report = json.loads((args.study / 'latest.json').read_text())
    else:
        lock = WorldLock(args.study)
        try:
            report = collect(args.study)
        finally:
            lock.close()
    print(text_report(report))
    if current_alerts(report):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
