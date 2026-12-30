#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
if [[ -x .venv/bin/python ]]; then
    exec .venv/bin/python -u server/history_desktop.py
fi
if command -v python3 >/dev/null 2>&1 && python3 -c 'import sys;sys.exit(sys.version_info < (3,10))'; then
    exec python3 -u server/history_desktop.py --read-only
fi
echo "请先按 README 安装 Python 3.10 或更高版本。"
exit 1
