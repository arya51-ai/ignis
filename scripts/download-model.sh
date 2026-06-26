#!/usr/bin/env bash
# Download a Qwen2.5-0.5B-Instruct GGUF into ./models.
#
# usage:
#   ./scripts/download-model.sh            # q8_0 (recommended, ~640 MB)
#   ./scripts/download-model.sh q4_0       # smaller, ~410 MB
#   ./scripts/download-model.sh fp16       # full precision, ~1.2 GB
set -euo pipefail

variant="${1:-q8_0}"
case "$variant" in
  q8_0|q4_0|fp16) ;;
  *) echo "unknown variant '$variant' (want q8_0 | q4_0 | fp16)"; exit 1 ;;
esac

file="qwen2.5-0.5b-instruct-${variant}.gguf"
url="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/${file}"

dir="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$dir"
dest="$dir/$file"

if [ -f "$dest" ]; then
  echo "already have $dest"
  exit 0
fi

echo "downloading $file ..."
curl -L --fail --progress-bar -o "$dest" "$url"
echo "saved to $dest"
echo
echo "run it with:"
echo "  cargo run --release -- run -m models/$file -p \"Hello!\""
