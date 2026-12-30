#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
    bash scripts/setup_macos.sh
fi

export PYTHONUTF8=1
entry=(server/asr_server.py)
remote="$HOME/Library/Application Support/ClassroomASR/Remote"
if [[ -f tools/.paired-enabled && -f "$remote/pairing.json" && -x "$remote/cloudflared" ]]; then
    export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
    entry=(scripts/paired_access.py start)
    echo "正在启动课堂转录和手机自动配对。按 Control+C 停止。"
fi
if command -v caffeinate >/dev/null 2>&1; then
    exec caffeinate -i -s .venv/bin/python -u "${entry[@]}"
else
    exec .venv/bin/python -u "${entry[@]}"
fi
