"""Generate a read-only electronic morphology trajectory from a study."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic.observation import population_at
from simulation.electronic.phenotype import morphology_id, phenotype


def grouped(population):
    forms = {}
    for group in population:
        form = phenotype(group['code'])
        item = forms.setdefault(form['id'], {'id': form['id'], 'count': 0,
            'genotypes': 0, 'role': form['role'], 'architecture': form['architecture']})
        item['count'] += group['count']
        item['genotypes'] += 1
    return sorted(forms.values(), key=lambda item: (-item['count'], item['id']))


def recent_transitions(directory, window=4096):
    path = Path(directory).resolve()/'world.sqlite3'
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True)) as db:
        end = db.execute('SELECT max(id) FROM ancestry').fetchone()[0] or 0
        rows = db.execute('''SELECT c.code,p.code FROM ancestry c
            JOIN ancestry p ON p.id=c.parent WHERE c.id>? AND c.changes>0''',
            (max(0, end-window),))
        counts, retained, changed = Counter(), 0, 0
        for child, parent in rows:
            before = morphology_id(json.loads(parent)); after = morphology_id(json.loads(child))
            counts[(before, after)] += 1
            retained += before == after
            changed += before != after
    return {'window_start_id': max(0, end-window), 'changed': changed, 'retained': retained,
            'top': [{'parent': a, 'child': b, 'count': n}
                    for (a,b),n in counts.most_common(12)]}


def build(study):
    study = Path(study).resolve()
    latest = json.loads((study/'latest.json').read_text(encoding='utf-8'))
    manifest = json.loads((study/'manifest.json').read_text(encoding='utf-8'))
    common_tick = min(item['tick'] for item in latest['worlds'].values())
    ticks = sorted({0, common_tick, *(round(common_tick*i/8) for i in range(1,8))})
    trajectory, transitions = [], {}
    lines = ['# OVIS 电子生命体态轨迹', '',
             '体态是可执行模块的有序骨架：感知、计算、输出、预留、复制、复制环、分裂、控制和迁移。',
             '它不使用碳基外形分类；不同算术opcode可以属于同一模块骨架。', '',
             '| tick | 世界 | 体态数 | 主导体态 | 数量/总数 | 占比 | 功能角色 | 模块骨架 |',
             '|---:|---|---:|---|---:|---:|---|---|']
    for tick in ticks:
        for spec in manifest['worlds']:
            population = population_at(spec['directory'], tick)
            forms = grouped(population)
            total = sum(item['count'] for item in forms)
            top = forms[0] if forms else None
            row = {'tick': tick, 'world': spec['name'], 'forms': len(forms),
                   'population': total, 'dominant': top}
            trajectory.append(row)
            if top:
                lines.append(f"| {tick} | {spec['name']} | {len(forms)} | `{top['id']}` | "
                             f"{top['count']}/{total} | {top['count']/total:.1%} | "
                             f"{top['role']} | `{top['architecture']}` |")
            else:
                lines.append(f"| {tick} | {spec['name']} | 0 | 灭绝 | 0/0 | — | — | — |")
    lines += ['', '## 近期亲子体态跃迁', '']
    for spec in manifest['worlds']:
        evidence = recent_transitions(spec['directory'])
        transitions[spec['name']] = evidence
        lines += [f"### {spec['name']}", '',
                  f"最近最多4096次出生：体态改变 {evidence['changed']}；代码变化但模块骨架保留 {evidence['retained']}。", '',
                  '| 亲代体态 | 子代体态 | 次数 |', '|---|---|---:|']
        lines += [f"| `{r['parent']}` | `{r['child']}` | {r['count']} |" for r in evidence['top']]
        if not evidence['top']:
            lines.append('| — | — | 0 |')
        lines.append('')
    lines += ['## 解释边界', '',
              '体态占比显示执行架构在种群中的延续与替换；它不自动证明该架构可独立繁殖或具有适应优势。',
              '需要同时检查真实谱系后代和共同基质配对复测。体态分化、保留或收敛均不等于开放式进化。']
    return '\n'.join(lines)+'\n', {'common_tick': common_tick, 'ticks': ticks,
        'trajectory': trajectory, 'transitions': transitions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    args = parser.parse_args()
    markdown, data = build(args.study)
    (args.study/'morphology-report.md').write_text(markdown, encoding='utf-8')
    (args.study/'morphology-report-data.json').write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(args.study/'morphology-report.md')


if __name__ == '__main__':
    main()
