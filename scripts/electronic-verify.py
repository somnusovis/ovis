"""Cross-system deterministic continuation check. Does not modify the fixture."""
import argparse
import json
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.electronic.core import World


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture', type=Path, required=True)
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text(encoding='utf-8'))
    w = World.restore(fixture['snapshot'])
    initial = w.fingerprint()
    for _ in range(fixture['continue_ticks']):
        w.step()
        w.drain_events()
    result = {'platform': platform.platform(), 'python': platform.python_version(),
              'initial_fingerprint': initial, 'fingerprint': w.fingerprint(),
              'expected_fingerprint': fixture['expected_fingerprint'],
              'match': w.fingerprint() == fixture['expected_fingerprint'],
              'metrics': w.metrics()}
    print(json.dumps(result, indent=2))
    return 0 if result['match'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
