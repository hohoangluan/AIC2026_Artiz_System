#!/usr/bin/env bash
# Caption mọi batch bằng Gemma rồi dựng ba nhánh caption của /search (BM25, bge-m3, Vietnamese_Embedding).
# Chạy sau khi đã ingest; chạy lại được, frame đã có caption thì bỏ qua. Dùng venv của retrieval_app.
#   offline/05_gemma_ocr_caption/run_caption.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../paths.sh"
export DATA_ROOT HF_HOME="${HF_HOME:-$PROJECT_ROOT/offline/04_embedding_extraction/.model_cache/huggingface}"
PY="$PROJECT_ROOT/services/retrieval_app/.venv/bin/python"
cd "$DATA_ROOT"

# Chỉ tạo một lần: chạy lại sau khi đã có caption thì rep đổi, frame trùng lấp sai nguồn.
[[ -f output/caption_dups_097.jsonl ]] || "$PY" "$HERE/caption_dups.py"
for kf in output/batch*/layer_2/keyframes/pipeline_g; do
    b="${kf#output/}"; b="${b%%/*}"
    mkdir -p "output/$b/layer_3/gemma"
    "$PY" -u "$HERE/gemma_ocr.py" --task caption --frames "$kf" --out "output/$b/layer_3/gemma/caption_p3.jsonl" --skip output/caption_dups_097.jsonl
done
"$PY" "$HERE/caption_merge.py"
"$PROJECT_ROOT/services/indexing/run.sh" update-caption /data/output/caption_final.jsonl
"$PY" "$HERE/caption_embed.py" bge viemb
"$PY" "$HERE/caption_index.py" bge viemb
