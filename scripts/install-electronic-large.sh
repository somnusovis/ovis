#!/usr/bin/env bash
# Two dedicated-VM high-capacity ecologies. Existing worlds are never replaced.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_path="${OVIS_PYTHON:-$HOME/venvs/ovis/bin/python}"
cd "$project_root"
"$python_path" scripts/electronic-preflight.py
mkdir -p "$HOME/.config/systemd/user" studies/high-capacity-zh
for suffix in a b; do
  if [[ "$suffix" == a ]]; then
    unit="ovis-electronic-large"
    world="runs/electronic/vm-ecosystem-zh"
    config="configs/electronic/vm-large-zh.json"
  else
    unit="ovis-electronic-large-b"
    world="runs/electronic/vm-ecosystem-zh-b"
    config="configs/electronic/vm-large-zh-b.json"
  fi
  if [[ -e "$world/world.sqlite3" ]]; then
    "$python_path" -m simulation.electronic inspect "$world/world.sqlite3" >/dev/null
  fi
  cat > "$HOME/.config/systemd/user/$unit.service" <<EOF
[Unit]
Description=OVIS 大型常驻电子生命生态 $suffix（中文终端）
StartLimitIntervalSec=300
StartLimitBurst=3

[Service]
Type=simple
WorkingDirectory=$project_root
ExecStart="$python_path" -m simulation.electronic run --world $world --config $config --rate 32 --disk-limit-mb 8192 --rss-limit-mb 768
Restart=on-failure
RestartSec=10
TimeoutStopSec=30
MemoryMax=1024M
CPUQuota=80%
NoNewPrivileges=true
UMask=0077

[Install]
WantedBy=default.target
EOF
done
"$python_path" - "$project_root" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); path=root/'studies/high-capacity-zh/manifest.json'
manifest={'worlds':[
 {'name':'大型生态A','directory':str(root/'runs/electronic/vm-ecosystem-zh')},
 {'name':'大型生态B','directory':str(root/'runs/electronic/vm-ecosystem-zh-b')}],
 'purpose':'同规模高强度电子生态长期对照'}
if path.exists() and json.loads(path.read_text()) != manifest:
    raise RuntimeError('Existing high-capacity study manifest differs')
path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
PY
cat > "$HOME/.config/systemd/user/ovis-electronic-large-observe.service" <<EOF
[Unit]
Description=OVIS 大型电子生态只读采样

[Service]
Type=oneshot
WorkingDirectory=$project_root
ExecStart="$python_path" -m simulation.electronic.observation --study studies/high-capacity-zh
MemoryMax=192M
CPUQuota=20%
TimeoutStartSec=90
NoNewPrivileges=true
UMask=0077
EOF
cat > "$HOME/.config/systemd/user/ovis-electronic-large-observe.timer" <<'EOF'
[Unit]
Description=每5分钟采样大型电子生态

[Timer]
OnCalendar=*-*-* *:00/5:00
Persistent=true
RandomizedDelaySec=10
AccuracySec=1
Unit=ovis-electronic-large-observe.service

[Install]
WantedBy=timers.target
EOF
systemctl --user daemon-reload
systemd-analyze --user verify "$HOME/.config/systemd/user/ovis-electronic-large.service" \
  "$HOME/.config/systemd/user/ovis-electronic-large-b.service" \
  "$HOME/.config/systemd/user/ovis-electronic-large-observe.service" \
  "$HOME/.config/systemd/user/ovis-electronic-large-observe.timer"
systemctl --user enable ovis-electronic-large.service ovis-electronic-large-b.service
systemctl --user restart ovis-electronic-large.service ovis-electronic-large-b.service
"$python_path" - <<'PY'
import time
from simulation.electronic.observation import observe
for world in ('runs/electronic/vm-ecosystem-zh','runs/electronic/vm-ecosystem-zh-b'):
    deadline=time.monotonic()+30
    while True:
        try:
            observe(world); break
        except Exception:
            if time.monotonic() >= deadline: raise
            time.sleep(.2)
PY
systemctl --user start ovis-electronic-large-observe.service
systemctl --user enable --now ovis-electronic-large-observe.timer
"$python_path" -m simulation.electronic.observation --study studies/high-capacity-zh --report
