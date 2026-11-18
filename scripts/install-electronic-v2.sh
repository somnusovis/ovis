#!/usr/bin/env bash
# Install one separate low-impact v2 canary. No v1 unit or path is modified.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_path="${OVIS_PYTHON:-$HOME/venvs/ovis/bin/python}"
cd "$project_root"
"$python_path" -c 'import sys,psutil; assert sys.version_info >= (3,10)'
"$python_path" scripts/electronic-v2-preflight.py
world="runs/electronic-v2/vm-canary"
config="configs/electronic-v2/vm-canary.json"
if [[ -e "$world/world.sqlite3" ]]; then
  echo '拒绝：v2 canary 目录内发现 v1 数据库。' >&2
  exit 1
fi
if [[ -e "$world/world-v2.sqlite3" ]]; then
  "$python_path" -m simulation.electronic_v2 inspect "$world/world-v2.sqlite3" >/dev/null
fi
if [[ "$project_root" == *'%'* || "$python_path" == *'%'* || "$project_root" == *'"'* || "$python_path" == *'"'* ]]; then
  echo '项目和解释器路径不能包含百分号或双引号。' >&2
  exit 1
fi
mkdir -p "$HOME/.config/systemd/user" "$world" studies/electronic-v2-canary
cat > "$HOME/.config/systemd/user/ovis-electronic-v2-canary.service" <<EOF
[Unit]
Description=OVIS v2 电子生命 canary（中文终端，独立于 v1）
StartLimitIntervalSec=300
StartLimitBurst=3

[Service]
Type=simple
WorkingDirectory=$project_root
ExecStart="$python_path" -m simulation.electronic_v2 run --world $world --config $config --rate 16 --disk-limit-mb 2048 --rss-limit-mb 512
Restart=on-failure
RestartSec=10
TimeoutStopSec=30
MemoryMax=640M
CPUQuota=35%
NoNewPrivileges=true
UMask=0077

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemd-analyze --user verify "$HOME/.config/systemd/user/ovis-electronic-v2-canary.service"
systemctl --user enable --now ovis-electronic-v2-canary.service
deadline=$((SECONDS+30))
until "$python_path" scripts/electronic-v2-verify.py "$world" >/dev/null 2>&1; do
  if (( SECONDS >= deadline )); then
    systemctl --user --no-pager status ovis-electronic-v2-canary.service
    exit 1
  fi
  sleep 1
done
systemctl --user --no-pager status ovis-electronic-v2-canary.service
"$python_path" -m simulation.electronic_v2 watch --once --page 9 --world "$world"
