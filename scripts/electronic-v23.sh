#!/usr/bin/env bash
# Terminal-only entry point for the isolated v2.3 substrate.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
for candidate in "${OVIS_PYTHON:-}" "$HOME/venvs/ovis/bin/python" python3; do
  [[ -n "$candidate" ]] || continue
  if "$candidate" -c 'import sys,psutil; assert sys.version_info >= (3,10)' >/dev/null 2>&1; then
    exec "$candidate" -m simulation.electronic_v23 "$@"
  fi
done
echo '需要 Python >=3.10 和 psutil；可用 OVIS_PYTHON 指定现有解释器。' >&2
exit 1
