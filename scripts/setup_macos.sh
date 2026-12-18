#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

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
    cp config.example.json config.json
    echo "已创建 config.json，请设置 serverUrl 和 token。"
fi

if [[ "$(uname -m)" == "arm64" ]]; then
    echo "Apple Silicon：Qwen 校正将使用 MLX，模型首次启动时自动下载。"
    echo "可选预下载：.venv/bin/hf download mlx-community/Qwen3-ASR-1.7B-bf16"
else
    echo "Intel Mac：Qwen 校正将使用 PyTorch CPU，请先下载 server/models/Qwen3-ASR-1.7B。"
fi

echo "依赖安装完成。执行 ./启动服务.command 启动服务。"
