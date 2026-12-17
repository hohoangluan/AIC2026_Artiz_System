#!/usr/bin/env bash
# Thao tác với stack DB: Milvus (vector) + Elasticsearch (BM25) + MongoDB (nguồn sự thật).
#
#   ./run.sh up                        # bật stack, chờ tới khi healthy
#   ./run.sh down                      # tắt, GIỮ data
#   ./run.sh reset                     # tắt + XOÁ sạch data (hỏi xác nhận)
#   ./run.sh status                    # health 3 DB + số liệu đã nạp
#   ./run.sh logs [service]            # xem log, mặc định elasticsearch
#   ./run.sh test                      # pytest (cần stack đang chạy)
#   ./run.sh init                      # tạo index/collection rỗng (1 lần, sau reset)
#   ./run.sh ingest-batch1 [cờ...]     # nạp output/batch1 (layer 1/2/3 + SigLIP2), chỉ đọc qua mount /data:ro
#         ./run.sh ingest-batch1 --videos L01_V001      # 1 video
#         ./run.sh ingest-batch1 --resume               # chỉ video chưa xong
#   ./run.sh ingest-batch2 [cờ...]     # như trên cho output/batch2; cờ thêm truyền thẳng cho indexdb.ingest_batch1
#   ./run.sh shell                     # python REPL đã nối sẵn 3 DB
#
# Mọi lệnh chạy code đều tự `docker build` trước, nên sửa code xong chạy được ngay.
# DATA_ROOT: thư mục chứa dataset/ và output/ (mặc định gốc repo), mount vào /data.
# `api` đòi header `x-api-key` khi đặt API_KEY trong .env cạnh file này.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

IMAGE=artiz-indexing
DATA_ROOT="$(cd "${DATA_ROOT:-../..}" && pwd)"
DB_ENV=(-e MONGO_URI=mongodb://root:rootpass@mongodb:27017
        -e ELASTICSEARCH_URI=http://elasticsearch:9200
        -e MILVUS_URI=http://standalone:19530
        -e DATA_ROOT=/data)

# Chạy python trong container: nối network compose + gắn thư mục dữ liệu các layer
# vào /data (chỉ đọc). Tên /data phải khớp `--root /data` bên dưới.
py() {
    docker build -q -t "$IMAGE" . > /dev/null
    # -i để `py - <<'PY'` đọc được script qua stdin
    docker run --rm -i --network milvus -v "$DATA_ROOT:/data:ro" "${DB_ENV[@]}" "$IMAGE" python "$@"
}

case "${1:-}" in
up)
    docker compose up -d
    # port publish trên host (khớp override nếu có)
    es_port=$(docker compose port elasticsearch 9200 | sed 's/.*://')
    mv_port=$(docker compose port standalone 9091 | sed 's/.*://')
    echo "== Chờ healthy =="
    healthy=""
    for i in $(seq 1 30); do
        sleep 5
        es=$(curl -sf --max-time 3 "http://127.0.0.1:$es_port/_cluster/health" > /dev/null && echo ok || true)
        mv=$(curl -sf --max-time 3 "http://127.0.0.1:$mv_port/healthz" > /dev/null && echo ok || true)
        [ "$es$mv" = "okok" ] && { healthy=1; echo "   sẵn sàng sau $((i*5))s"; break; }
        echo "   [$((i*5))s] ES=${es:-chưa} Milvus=${mv:-chưa}"
    done
    if [ -z "$healthy" ]; then
        echo "   THẤT BẠI sau 150s -- xem thêm: docker compose logs --tail 50" >&2
        exit 1
    fi
    echo "Attu (Milvus UI): http://localhost:$(docker compose port attu 3000 | sed 's/.*://')    Elasticvue (ES UI): http://localhost:$(docker compose port elasticvue 8080 | sed 's/.*://')"
    echo "API: http://localhost:$(docker compose port api 8000 | sed 's/.*://')"
    ;;
down)
    docker compose down
    ;;
reset)
    read -rp "XOÁ SẠCH toàn bộ data trong Milvus/Elastic/Mongo? [y/N] " ans
    [ "$ans" = "y" ] || { echo "huỷ."; exit 0; }
    docker compose down -v
    ;;
logs)
    docker compose logs -f --tail 50 "${2:-elasticsearch}"
    ;;
status)
    docker compose ps -a --format "table {{.Name}}\t{{.Status}}"
    py - <<'PY'
from indexdb.config import Config
from indexdb.mongo import MongoStore
from indexdb.elastic import ElasticStore
from indexdb.milvus import MilvusStore
cfg = Config.from_env()
s, es, mv = MongoStore(cfg), ElasticStore(cfg), MilvusStore(cfg)
print("\nMONGO   videos=%d shots=%d frames=%d segments=%d" % (
    s.videos.count_documents({}), s.shots.count_documents({}),
    s.frames.count_documents({}), s.transcript_segments.count_documents({})))
if es.client.indices.exists(index=es.index_name):
    es.client.indices.refresh(index=es.index_name)
    print("ELASTIC docs=%d" % es.client.count(index=es.index_name)["count"])
for name in mv.collection_names().values():
    if mv.client.has_collection(name):
        print("MILVUS  %-20s rows=%s" % (name, mv.client.get_collection_stats(name)["row_count"]))
done = [d["_id"] for d in s.ingest_status.find({"steps.elastic.status": "done"}, {"_id": 1})]
print("\nĐã nạp xong %d video: %s" % (len(done), ", ".join(sorted(done)[:5]) + (" ..." if len(done) > 5 else "")))
PY
    ;;
test)
    if [ ! -d tests ]; then
        echo "Không có tests/ trong bản clone này (git-ignored) -- copy từ máy dev hoặc bỏ qua."
        exit 0
    fi
    docker build -q -t "$IMAGE" . > /dev/null
    docker run --rm --network milvus "${DB_ENV[@]}" "$IMAGE" \
        python -m pytest -q -p no:cacheprovider --basetemp=/tmp/pt
    ;;
init)
    py -m indexdb.init_stores
    ;;
ingest-batch1|ingest-batch2)
    b="${1#ingest-}"; shift
    o=/data/output/$b
    # DeepSolo (offline/03_ocr) phủ các frame Gemma chưa kịp OCR -> field ocr_api.
    api=()
    [[ -d $DATA_ROOT/output/$b/layer_3/ocr/claims/done ]] && OUTPUT_DIR="$DATA_ROOT/output/$b/layer_3/ocr" ../../offline/03_ocr/run_shards.sh merge \
        && api=(--ocr-api "$o/layer_3/ocr/output_ocr.json")
    py -m indexdb.ingest_batch1 --batch "$b" --root "/data/dataset/$b" \
        --keyframes-dir "$o/layer_2/keyframes/pipeline_g" \
        --ocr "$o/layer_3/gemma/gemma_ocr*.jsonl" \
        --shots "$o/layer_1/shots.jsonl" \
        --transcripts "$o/layer_2/shot_transcripts.jsonl" \
        --asr-segments "$o/layer_1/whisper.jsonl" \
        --siglip2-dir "$o/siglip" "${api[@]}" "$@"
    ;;
update-ocr)
    shift
    py -m indexdb.update_ocr "$@"
    ;;
update-caption)
    shift
    py -m indexdb.update_caption "$@"
    ;;
shell)
    docker build -q -t "$IMAGE" . > /dev/null
    docker run --rm -it --network milvus -v "$DATA_ROOT:/data:ro" "${DB_ENV[@]}" "$IMAGE" python -i -c "
from indexdb.config import Config
from indexdb.mongo import MongoStore
from indexdb.elastic import ElasticStore
from indexdb.milvus import MilvusStore
from indexdb.read import Reader
cfg = Config.from_env(); s = MongoStore(cfg); es = ElasticStore(cfg); mv = MilvusStore(cfg)
r = Reader(cfg)
print('Sẵn: r (Reader), s (mongo), es (elastic), mv (milvus). VD: r.search_ocr(\"chợ hoa\")')"
    ;;
*)
    sed -n '2,22p' "$0"
    exit 1
    ;;
esac
