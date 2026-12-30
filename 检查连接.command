#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
echo "正在准备连接检查。不会录音或重启服务。"
work="$(mktemp -d -t classroom-check)"
trap 'rm -f "$work/check"; rmdir "$work"' EXIT
xcrun swiftc -parse-as-library ios/ClassroomASR/Core/*.swift scripts/check_connection.swift -o "$work/check"
"$work/check"
