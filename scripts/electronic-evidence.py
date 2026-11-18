"""Offline validation runs, explicitly separate from the continuing demo world."""
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psutil
from simulation.electronic.core import Config, World
from simulation.electronic.storage import Store


def main():
    root = Path(__file__).resolve().parents[1] / 'artifacts/electronic-v1'
    root.mkdir(parents=True, exist_ok=True)
    fixture_dir = root / 'fixtures'
    fixture_dir.mkdir(exist_ok=True)
    w = World()
    for _ in range(173):
        w.step()
        w.drain_events()
    initial = w.snapshot()
    for _ in range(257):
        w.step()
        w.drain_events()
    fixture = {'snapshot': initial, 'continue_ticks': 257, 'expected_fingerprint': w.fingerprint()}
    (fixture_dir / 'restore.json').write_text(json.dumps(fixture), encoding='utf-8')
    (fixture_dir / 'expected.json').write_text(json.dumps({'fingerprint': w.fingerprint(), 'metrics': w.metrics()}, indent=2), encoding='utf-8')
    results = []
    proc = psutil.Process()
    for seed in (7, 19, 20260928):
        for enabled in (False, True):
            name = f'seed-{seed}-mutation-{int(enabled)}'
            directory = root / 'validation-worlds' / name
            if (directory / 'world.sqlite3').exists():
                raise RuntimeError(f'{name} already exists; use the existing evidence, do not silently overwrite')
            s = Store(directory)
            cfg = Config(seed=seed, mutation_enabled=enabled)
            w, _ = s.load_or_create(cfg)
            start = time.monotonic()
            peak = 0
            ledger_error = 0
            for i in range(6000):
                w.step()
                if (i+1) % 80 == 0:
                    s.save(w)
                    peak = max(peak, proc.memory_info().rss)
                    balance = sum(p.credit for p in w.programs.values())
                    ledger_error = max(ledger_error, abs(balance - (w.initial_credits+w.credits_issued-w.credits_spent-w.credits_lost)))
                if w.used_memory > cfg.memory_words or len(w.programs) > cfg.max_population:
                    raise AssertionError('resource cap violated')
            s.save(w)
            reproducing_variants = s.db.execute('SELECT count(*) FROM ancestry WHERE changes>0 AND offspring>0').fetchone()[0]
            stable_inheritance = s.db.execute('SELECT count(*) FROM ancestry c JOIN ancestry p ON c.parent=p.id WHERE p.changes>0 AND c.genotype=p.genotype').fetchone()[0]
            row = {'name': name, 'config': asdict(cfg), 'metrics': w.metrics(),
                   'reproducing_mutants': reproducing_variants, 'unchanged_children_of_mutants': stable_inheritance,
                   'peak_process_rss_mb': round(peak/2**20, 2), 'max_credit_ledger_error': ledger_error,
                   'seconds': round(time.monotonic()-start, 3), 'fingerprint': w.fingerprint()}
            s.close()
            results.append(row)
            print(json.dumps(row), flush=True)
    report = {'purpose': 'mechanism and repeatability validation, not the live experiment',
              'platform': platform.platform(), 'python': sys.version,
              'ticks_per_run': 6000, 'runs': results,
              'limitations': ['Engineered initial replicator and arithmetic task economy.',
                             'Mutation consumes RNG; equal seeds do not imply identical external request streams.',
                             'Diversity and generations are not proof of adaptation or open-ended evolution.',
                             'Accelerated tick count is not a 24-hour wall-clock endurance test.']}
    (root / 'mechanism-evidence.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
