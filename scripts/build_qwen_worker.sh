#!/bin/bash
# Optional argument: an existing git checkout containing the pinned commit.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
pin=924694251d9e0f18e5d86bbd06aa3ab5f870002d
mkdir -p "$root/tools"
tmp=$(mktemp -d "$root/tools/build-qwen.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

src=${1:-}
if [[ -z "$src" ]]; then
    src="$tmp/upstream"
    git init -q "$src"
    git -C "$src" fetch --depth=1 https://github.com/antirez/qwen-asr.git "$pin"
fi
# Use the pinned sources, even if the checkout has unrelated local changes.
git -C "$src" archive "$pin" LICENSE 'qwen_asr*.c' 'qwen_asr*.h' | tar -xf - -C "$tmp"

cd "$tmp"
cc=${CC:-cc}
flags=(-O3 -march=native -ffast-math -Wall -Wextra -DUSE_BLAS -I.)
case "$(uname -s)" in
    Darwin) flags+=(-DACCELERATE_NEW_LAPACK); libs=(-framework Accelerate) ;;
    Linux)  flags+=(-DUSE_OPENBLAS -I/usr/include/openblas); libs=(-lopenblas) ;;
    *) echo "仅支持 macOS 和 Linux。" >&2; exit 1 ;;
esac

# Reuse the worker's tokenizer rather than parsing vocab and merges for each cut.
"$cc" "${flags[@]}" -Dqwen_tokenizer_load=borrow_tokenizer -Dqwen_tokenizer_free=return_tokenizer \
    -c qwen_asr.c -o qwen_asr.o
"$cc" "${flags[@]}" "$root/server/qwen_worker.c" qwen_asr.o qwen_asr_*.c \
    "${libs[@]}" -lm -lpthread -o qwen_asr_worker
mv LICENSE "$root/tools/qwen_asr_worker.LICENSE"
mv qwen_asr_worker "$root/tools/qwen_asr_worker"
echo "已构建 tools/qwen_asr_worker (antirez/qwen-asr $pin)"
