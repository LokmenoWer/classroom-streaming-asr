#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
    bash scripts/setup_macos.sh
fi

export PYTHONUTF8=1
if command -v caffeinate >/dev/null 2>&1; then
    exec caffeinate -i -s .venv/bin/python -u server/asr_server.py
else
    exec .venv/bin/python -u server/asr_server.py
fi
