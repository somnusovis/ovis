#!/usr/bin/env bash
# Explicitly invoked installation of a per-user systemd service; no root required.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_path="${OVIS_PYTHON:-$HOME/venvs/ovis/bin/python}"
"$python_path" -c 'import sys,psutil; assert sys.version_info >= (3,10)'
"$python_path" "$project_root/scripts/electronic-preflight.py"
if [[ "$project_root" == *'%'* || "$python_path" == *'%'* || "$project_root" == *'"'* || "$python_path" == *'"'* ]]; then
  echo 'Use a directory path without percent signs or double quotes.' >&2
  exit 1
fi
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/ovis-electronic.service" <<EOF
[Unit]
Description=OVIS persistent electronic life (terminal only)
StartLimitIntervalSec=300
StartLimitBurst=3

[Service]
Type=simple
WorkingDirectory=$project_root
ExecStart="$python_path" -m simulation.electronic run --world runs/electronic/vm-first --rate 8
Restart=on-failure
RestartSec=10
TimeoutStopSec=20
MemoryMax=384M
CPUQuota=50%
NoNewPrivileges=true
UMask=0077

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemd-analyze --user verify "$HOME/.config/systemd/user/ovis-electronic.service"
systemctl --user enable --now ovis-electronic.service
systemctl --user --no-pager status ovis-electronic.service
