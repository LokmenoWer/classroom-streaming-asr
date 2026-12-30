#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
if [[ ! -x .venv/bin/python ]]; then
    echo "请先按 README 配置本机 Python 环境。"
    exit 1
fi
exec .venv/bin/python -u scripts/update_iphone.py "$@"
