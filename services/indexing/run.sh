#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
case "${1:-}" in
  up) docker compose up -d --build --wait ;;
  down) docker compose down ;;
  status) docker compose ps ;;
  logs) docker compose logs -f --tail 50 "${2:-api}" ;;
  init) docker compose run --rm app python -m indexdb.init_stores ;;
  ingest-batch1)
    shift
    docker compose run --rm app python -m indexdb.ingest_batch1 \
      --root /data/dataset_batch1 \
      --keyframes-dir /data/offline/02_keyframe_extraction/benchmark_batch1_v2/pipeline_g \
      --ocr /data/offline/03_ocr/output_batch1/output_vietocr_merged.json \
      --siglip2-dir /data/offline/04_embedding_extraction/artifacts/siglip_batch1_v2 "$@"
    ;;
  *) echo 'Usage: ./run.sh {up|down|status|logs [service]|init|ingest-batch1 [args]}' >&2; exit 1 ;;
esac
