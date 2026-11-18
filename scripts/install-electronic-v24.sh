#!/usr/bin/env bash
# Install only a new v2.4 canary; never change v1/v2/v2.3 services or worlds.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_path="${OVIS_PYTHON:-$HOME/venvs/ovis/bin/python}"
world="runs/electronic-v24/vm-canary"
config="configs/electronic-v24/vm-canary.json"
unit="$HOME/.config/systemd/user/ovis-electronic-v24-canary.service"
cd "$project_root"
"$python_path" -c 'import sys,psutil; assert sys.version_info >= (3,10)'
"$python_path" -m simulation.electronic_v24 --help >/dev/null
mkdir -p studies/electronic-v24-growth
"$python_path" scripts/electronic-v24-preflight.py > studies/electronic-v24-growth/vm-preflight.json
if [[ -e "$world/world.sqlite3" || -e "$world/world-v2.sqlite3" ||
      -e "$world/world-v23.sqlite3" ]]; then
  echo '拒绝：v2.4 canary 目录含有旧版世界数据库。' >&2
  exit 1
fi
if [[ -e "$world/world-v24.sqlite3" ]]; then
  "$python_path" -m simulation.electronic_v24 inspect "$world/world-v24.sqlite3" >/dev/null
fi
if [[ -e "$unit" ]]; then
  echo '拒绝覆盖既有 v2.4 服务单元；请先检查现有部署。' >&2
  exit 1
fi
if [[ "$project_root" == *'%'* || "$python_path" == *'%'* ||
      "$project_root" == *'"'* || "$python_path" == *'"'* ]]; then
  echo '项目和解释器路径不能包含百分号或双引号。' >&2
  exit 1
fi
mkdir -p "$HOME/.config/systemd/user" "$world"
created_unit=0
cleanup_failed_install() {
  status=$?
  if (( status != 0 && created_unit == 1 )); then
    systemctl --user disable --now ovis-electronic-v24-canary.service >/dev/null 2>&1 || true
    rm -f -- "$unit"
    systemctl --user daemon-reload >/dev/null 2>&1 || true
  fi
  exit "$status"
}
trap cleanup_failed_install EXIT
created_unit=1
cat > "$unit" <<EOF
[Unit]
Description=OVIS v2.4 电子生命内部插字 canary（独立世界）
StartLimitIntervalSec=300
StartLimitBurst=3

[Service]
Type=simple
WorkingDirectory=$project_root
ExecStart="$python_path" -m simulation.electronic_v24 run --world $world --config $config --rate 8 --disk-limit-mb 1024 --rss-limit-mb 512
Restart=on-failure
RestartSec=10
TimeoutStopSec=30
MemoryMax=640M
CPUQuota=20%
NoNewPrivileges=true
UMask=0077

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemd-analyze --user verify "$unit"
systemctl --user enable --now ovis-electronic-v24-canary.service
deadline=$((SECONDS+30))
until "$python_path" -m simulation.electronic_v24 inspect "$world/world-v24.sqlite3" >/dev/null 2>&1; do
  if (( SECONDS >= deadline )); then
    systemctl --user --no-pager status ovis-electronic-v24-canary.service
    exit 1
  fi
  sleep 1
done
"$python_path" -m simulation.electronic_v24 watch --once --page 9 --world "$world"
trap - EXIT
