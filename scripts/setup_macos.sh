#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "此脚本用于 macOS。"
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    for candidate in python3.11 python3.12 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(not ((3, 11) <= sys.version_info[:2] < (3, 13)))'; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
fi
if [[ -z "$PYTHON_BIN" ]] && command -v uv >/dev/null 2>&1; then
    echo "未检测到 Python 3.11/3.12，正在通过 uv 安装 Python 3.11…"
    uv python install 3.11
    PYTHON_BIN="$(uv python find 3.11)"
fi
if [[ -z "$PYTHON_BIN" ]]; then
    echo "请先安装 Python 3.11 或 3.12：https://www.python.org/downloads/macos/"
    exit 1
fi

"$PYTHON_BIN" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r server/requirements-macos.txt

if [[ ! -f config.json ]]; then
    .venv/bin/python -c 'from server.asr_server import load_config; load_config()'
    echo "已生成 config.json 和随机令牌，请按 README 配置手机连接地址。"
fi

echo "依赖已安装。Intel Mac 需先下载 PyTorch 模型，Apple Silicon 首次启动会自动下载 MLX 模型。"
