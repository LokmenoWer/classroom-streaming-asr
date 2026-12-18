#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
    bash scripts/setup_macos.sh
fi

export PYTHONUTF8=1
exec .venv/bin/python -u server/asr_server.py
