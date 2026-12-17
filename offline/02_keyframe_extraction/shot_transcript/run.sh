#!/usr/bin/env bash
# Layer 2 (CPU): ghép transcript (whisper.jsonl) của layer 1 vào shot (shots.jsonl),
# chạy thẳng bằng python3 hệ thống.
#
#   BATCH=batch2 ./run.sh             # output/<batch>/layer_1 -> output/<batch>/layer_2/shot_transcripts.jsonl

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../paths.sh"
mkdir -p "$OUT/layer_2"

python3 "$SCRIPT_DIR/cpu_map_transcript.py" \
    --shots_path "$OUT/layer_1/shots.jsonl" \
    --whisper_path "$OUT/layer_1/whisper.jsonl" \
    --output_path "$OUT/layer_2/shot_transcripts.jsonl"
