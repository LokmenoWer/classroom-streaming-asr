#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
export PYTHONUTF8=1

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "此启动脚本用于 macOS。"
    exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
    bash scripts/setup_macos.sh
fi

if [[ ! -f config.json ]]; then
    cp config.example.json config.json
    echo "已创建 config.json，请设置 serverUrl 和 token 后重新启动。"
    exit 1
fi

exec .venv/bin/python -u server/asr_server.py
