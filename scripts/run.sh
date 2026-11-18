#!/usr/bin/env bash
# Digital Organism —— VM 级 Runtime 唯一入口。
#
# 这个脚本**只做转发**，不含任何环境逻辑。
# 逻辑全在 `python -m simulation.launcher` 里 —— 因为 shell 里写逻辑
# 既无法单测，也无法保证确定性（计划 §14 Phase 2c 硬约束）。
#
# 用法：
#   ./scripts/run.sh up
#   ./scripts/run.sh status
#   ./scripts/run.sh logs baseline
#   ./scripts/run.sh down
#   ./scripts/run.sh batch --config configs/environments/baseline.yaml --count 8
#
# 查看全部子命令：
#   ./scripts/run.sh --help

set -euo pipefail

# 定位项目根目录（本脚本在 <root>/scripts/ 下）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# 选 Python。
#
# 不能只按名字猜 —— 实测踩过两次：
#   ① `python3` 指向一个没装依赖的解释器 → ModuleNotFoundError: yaml
#   ② `python` 在 Git Bash 里指向沙箱自带的 3.13.12，同样没装 yaml
# 所以：
#   1. 优先读**机器本地指针文件** `.digital-organism-py`（一行，解释器绝对路径）
#      或环境变量 DIGITAL_ORGANISM_PY；
#   2. 再退回 .venv 与 PATH；
#   3. 每个候选都**真的试导入项目依赖**，第一个能导入 yaml + psutil 的胜出。
#
# 为什么用指针文件而不是在脚本里写死路径：
# 写死路径 = 换机器就坏，而且把开发机的路径塞进仓库是污染。
# 指针文件是本机配置，不进版本库。
PY_POINTER_FILE="${PROJECT_ROOT}/.digital-organism-py"

read_pointer() {
  local f="$1"
  [[ -f "${f}" ]] || return 1
  # 取第一个非空、非注释行。
  # **不要用 xargs 裁剪** —— xargs 会做反斜杠转义处理，
  # 把 Windows 路径 `D:\Python\python.exe` 变成 `D:Pythonpython.exe`（实测踩过）。
  local line
  line="$(grep -vE '^[[:space:]]*(#|$)' "${f}" | head -n1 | tr -d '\r')"
  # 用参数展开裁掉首尾空白（不碰任何字符）
  line="${line#"${line%%[![:space:]]*}"}"
  line="${line%"${line##*[![:space:]]}"}"
  [[ -n "${line}" ]] || return 1
  echo "${line}"
}

PY_CANDIDATES=(
  "${DIGITAL_ORGANISM_PY:-}"
  "$(read_pointer "${PY_POINTER_FILE}" || true)"
  "${PROJECT_ROOT}/.venv/Scripts/python.exe"
  "${PROJECT_ROOT}/.venv/bin/python"
  "python"
  "python3"
)

pick_python() {
  local cand
  for cand in "${PY_CANDIDATES[@]}"; do
    [[ -n "${cand}" ]] || continue
    if [[ -x "${cand}" ]] || command -v "${cand}" >/dev/null 2>&1; then
      if "${cand}" -c "import yaml, psutil" >/dev/null 2>&1; then
        echo "${cand}"
        return 0
      fi
    fi
  done
  return 1
}

if ! PY="$(pick_python)"; then
  echo "[run.sh] 找不到同时装了 yaml 与 psutil 的 Python 解释器。" >&2
  echo "[run.sh] 试过的候选：" >&2
  for c in "${PY_CANDIDATES[@]}"; do [[ -n "$c" ]] && echo "  - $c" >&2; done
  echo "[run.sh]" >&2
  echo "[run.sh] 解决办法（任选其一）：" >&2
  echo "[run.sh]   · 写一个指针文件：echo /path/to/python > ${PY_POINTER_FILE}" >&2
  echo "[run.sh]   · 或临时指定：DIGITAL_ORGANISM_PY=/path/to/python ./scripts/run.sh ..." >&2
  exit 127
fi

exec "${PY}" -m simulation.launcher "$@"
