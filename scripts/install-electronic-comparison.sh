#!/usr/bin/env bash
# Preserve vm-first; start two independent seeds and a read-only observation timer.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_path="${OVIS_PYTHON:-$HOME/venvs/ovis/bin/python}"
if [[ "$project_root" == *'%'* || "$python_path" == *'%'* || "$project_root" == *'"'* || "$python_path" == *'"'* ]]; then
  echo 'Use paths without percent signs or double quotes.' >&2
  exit 1
fi
cd "$project_root"
"$python_path" scripts/electronic-preflight.py
"$python_path" - "$project_root" <<'PY'
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
root=Path(sys.argv[1])
source=root/'runs/electronic/vm-first/world.sqlite3'
with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as db:
    saved=json.loads(db.execute('SELECT payload FROM checkpoints ORDER BY tick DESC LIMIT 1').fetchone()[0])
study=root/'studies/seed-comparison-20260929'
study.mkdir(parents=True,exist_ok=True)
worlds=[{'name':'original','directory':str(source.parent)}]
def write_once(path,value):
    if path.exists():
        if json.loads(path.read_text())!=value:
            raise RuntimeError('Existing configuration differs: '+str(path))
    else:
        path.write_text(json.dumps(value,indent=2))
for seed in (7,19):
    cfg=dict(saved['config'],seed=seed)
    world=root/f'runs/electronic/vm-seed-{seed}'
    if (world/'world.sqlite3').exists():
        with closing(sqlite3.connect((world/'world.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
            existing=json.loads(db.execute('SELECT payload FROM checkpoints ORDER BY tick DESC LIMIT 1').fetchone()[0])
            if existing['config']!=cfg or existing['rules']!=saved['rules']:
                raise RuntimeError('Existing control world has different rules/configuration')
    write_once(study/f'seed-{seed}.json',cfg)
    worlds.append({'name':f'seed-{seed}','directory':str(world)})
write_once(study/'manifest.json',{'worlds':worlds,'purpose':'24-hour observation and equal-tick seed comparison'})
PY
mkdir -p "$HOME/.config/systemd/user"
for seed in 7 19; do
  cat > "$HOME/.config/systemd/user/ovis-electronic-seed-$seed.service" <<EOF
[Unit]
Description=OVIS electronic life independent seed $seed
StartLimitIntervalSec=300
StartLimitBurst=3

[Service]
Type=simple
WorkingDirectory=$project_root
ExecStart="$python_path" -m simulation.electronic run --world runs/electronic/vm-seed-$seed --config studies/seed-comparison-20260929/seed-$seed.json --rate 8
Restart=on-failure
RestartSec=10
TimeoutStopSec=20
MemoryMax=384M
CPUQuota=25%
NoNewPrivileges=true
UMask=0077

[Install]
WantedBy=default.target
EOF
done
cat > "$HOME/.config/systemd/user/ovis-electronic-observe.service" <<EOF
[Unit]
Description=OVIS read-only seed comparison sampling

[Service]
Type=oneshot
WorkingDirectory=$project_root
ExecStart="$python_path" -m simulation.electronic.observation --study studies/seed-comparison-20260929
MemoryMax=192M
CPUQuota=25%
TimeoutStartSec=90
NoNewPrivileges=true
UMask=0077
EOF
cat > "$HOME/.config/systemd/user/ovis-electronic-observe.timer" <<'EOF'
[Unit]
Description=Sample OVIS worlds every five minutes

[Timer]
OnCalendar=*-*-* *:00/5:00
Persistent=true
RandomizedDelaySec=10
AccuracySec=1
Unit=ovis-electronic-observe.service

[Install]
WantedBy=timers.target
EOF
systemd-analyze --user verify "$HOME/.config/systemd/user/ovis-electronic-seed-7.service" \
  "$HOME/.config/systemd/user/ovis-electronic-seed-19.service" \
  "$HOME/.config/systemd/user/ovis-electronic-observe.service" \
  "$HOME/.config/systemd/user/ovis-electronic-observe.timer"
systemctl --user daemon-reload
systemctl --user enable --now ovis-electronic-seed-7.service ovis-electronic-seed-19.service
# Wait for initial checkpoints, not a fixed simulation duration.
"$python_path" - <<'PY'
import time
from simulation.electronic.observation import observe
for seed in (7,19):
    deadline=time.monotonic()+20
    while True:
        try:
            observe(f'runs/electronic/vm-seed-{seed}')
            break
        except Exception:
            if time.monotonic()>=deadline:
                raise
            time.sleep(.2)
PY
systemctl --user start ovis-electronic-observe.service
systemctl --user enable --now ovis-electronic-observe.timer
"$python_path" -m simulation.electronic.observation --study studies/seed-comparison-20260929 --report
