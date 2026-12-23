#!/usr/bin/env bash
# Requires Python 3, ffmpeg and a cached piper-tts installation for uvx.
set -euo pipefail
model=$(realpath "${1:?Pass the path to en_US-amy-medium.onnx}")
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 - <<'PY' | while IFS=$'\t' read -r wav prompt; do
import json
from pathlib import Path

for case in json.loads(Path("tests/live_cases.json").read_text()):
    print(case["wav"], case["text"], sep="\t")
PY
    uvx --offline --from piper-tts piper --noise-scale 0 --noise-w-scale 0 -m "$model" -f "$tmp/out.wav" <<< "$prompt"
    ffmpeg -nostdin -loglevel error -y -i "$tmp/out.wav" -ac 1 -ar 16000 -c:a pcm_s16le -fflags +bitexact "tests/$wav"
done
