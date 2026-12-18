#!/bin/bash
set -e
cd "$(dirname "$0")"
if ! .venv/bin/python -c "import tkinter" 2>/dev/null; then
    echo "请先按 README 安装服务端环境，并使用带 Tk 的 Python。"
    exit 1
fi
export PYTHONUTF8=1
exec .venv/bin/python server/tuner_app.py
