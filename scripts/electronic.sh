#!/usr/bin/env bash
# Terminal-only electronic experiment. Reuses the known VM environment if present.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
for candidate in "${OVIS_PYTHON:-}" "$HOME/venvs/ovis/bin/python" python3; do
  [[ -n "$candidate" ]] || continue
  if "$candidate" -c 'import sys,psutil; assert sys.version_info >= (3,10)' >/dev/null 2>&1; then
    exec "$candidate" -m simulation.electronic "$@"
  fi
done
echo 'Python >=3.10 with psutil is required. Set OVIS_PYTHON to the existing VM interpreter.' >&2
exit 1
