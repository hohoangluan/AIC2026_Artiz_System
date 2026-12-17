#!/usr/bin/env bash
# Chạy toàn bộ offline cho MỘT batch theo đúng thứ tự phụ thuộc rồi nạp vào DB. Mọi bước đều
# resume được: chết giữa chừng thì chạy lại đúng lệnh này. DB phải init một lần trước:
#   cd services/indexing && ./run.sh up && ./run.sh init
#
#   BATCH=batch1 offline/run_pipeline.sh
#
# Keyframe chỉ cần shots (không cần ASR) nên chạy trước ASR; OCR Gemma (API, không tốn GPU) chạy
# nền song song với ASR + SigLIP. Caption chạy riêng sau khi xong mọi batch: 05_gemma_ocr_caption/run_caption.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source paths.sh
export DATA_ROOT BATCH VIDEO_DIR
# GPU dùng chung: mỗi vòng chọn lại GPU theo VRAM trống lúc đó; thua OOM/không có chỗ thì đợi vòng sau.
retry() { local i; for i in $(seq 12); do "$@" && return 0; echo "vòng $i chưa xong, thử lại sau 3 phút"; sleep 180; done; return 1; }
step() { echo "== $(date '+%F %T') [$BATCH] $*"; }

shots_ok() { 01_av_preprocessing/run_shards.sh shots && 01_av_preprocessing/run_shards.sh merge && [[ -s $OUT/layer_1/shots.jsonl ]]; }
step "01 shots"; retry shots_ok
step "02 keyframes"; retry 02_keyframe_extraction/run_shards.sh

mkdir -p "$OUT/layer_3/gemma"
python3 05_gemma_ocr_caption/gemma_ocr.py --task ocr --frames "$OUT/layer_2/keyframes/pipeline_g" \
    --out "$OUT/layer_3/gemma/gemma_ocr.jsonl" > "$OUT/layer_3/gemma_ocr.log" 2>&1 &
OCR_PID=$!

asr_ok() { 01_av_preprocessing/run_shards.sh asr; 01_av_preprocessing/run_shards.sh merge; [[ -s $OUT/layer_1/whisper.jsonl ]]; }
step "01 asr"; retry asr_ok
step "02 shot_transcript"; 02_keyframe_extraction/shot_transcript/run.sh
step "04 siglip"; 04_embedding_extraction/run.sh
step "05 ocr gemma (đợi job nền)"; wait $OCR_PID

step "ingest"; ../services/indexing/run.sh ingest-"$BATCH" --purge
step "xong -> $OUT"
