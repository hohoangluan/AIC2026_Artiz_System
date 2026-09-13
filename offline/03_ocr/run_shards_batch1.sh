#!/usr/bin/env bash
# Worker-pool song song cho OCR stage 1 (PaddleOCR), batch1. Mỗi container tự
# claim video CHƯA ai làm qua claims dir dùng chung (tạo file O_EXCL, atomic
# kể cả trên NFS) -- nên thêm/bớt container bất cứ lúc nào KHÔNG cần tính lại
# từ đầu, khác bản round-robin tĩnh trước đây (video gán cứng theo index lúc
# khởi động, đổi NSHARDS là vỡ mapping).
#
# Cách dùng:
#   ./run_shards_batch1.sh              # launch N container nền (N = số GPU rảnh)
#   NSHARDS=4 ./run_shards_batch1.sh
#   FRAMES_DIR=/path/khac OUTPUT_DIR=/path/khac ./run_shards_batch1.sh
#   ./run_shards_batch1.sh add           # thêm 1 container vào GPU rảnh nhất hiện tại
#   ./run_shards_batch1.sh add 3         # thêm 1 container, ép GPU 3
#   ./run_shards_batch1.sh status        # xem tiến độ (video xong / tổng / đang claim)
#   ./run_shards_batch1.sh release       # nhả claim dở dang (container chết giữa chừng, chưa ghi done)
#   ./run_shards_batch1.sh merge         # gộp claims/done/*.json -> output_vietocr.json + output_paddle_origin.json
#
# Chạy merge sau khi status báo done == tổng số video.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

IMAGE_NAME="ocr-paddle"
FRAMES_DIR="${FRAMES_DIR:-$PROJECT_ROOT/offline/02_keyframe_extraction/benchmark_batch1/pipeline_g}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/output_batch1}"
CLAIMS_DIR="$OUTPUT_DIR/claims"
# PaddleOCR + VietOCR trên 1 GPU 2080 Ti (11 GB) dùng chung máy -- để chỗ cho
# process khác, đòi tối thiểu 3 GB free trước khi giao shard vào GPU đó.
MIN_FREE_MB="${MIN_FREE_MB:-3000}"
# Bỏ qua GPU đang tính toán bận dù còn dư VRAM, để không giành tài nguyên với
# job khác đang chạy trên máy chung này.
MAX_UTIL="${MAX_UTIL:-50}"
# Stage này là vòng lặp Python đơn luồng (không multi-thread), CPU chỉ dùng để
# decode/resize ảnh -- 2 core/shard là đủ dư. Ép ở tầng biến môi trường (không
# dùng docker --cpus/--cpuset-cpus): host này chạy kernel không có CFS
# bandwidth controller / cpuset cgroup nên cả hai flag đó đều bị Docker từ
# chối hoặc discard.
CPUS_PER_SHARD="${CPUS_PER_SHARD:-2}"

mkdir -p "$OUTPUT_DIR" "$CLAIMS_DIR/claimed" "$CLAIMS_DIR/done" "$SCRIPT_DIR/cache/paddlex" "$SCRIPT_DIR/cache/torch"

pick_gpus() {
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits \
        | awk -F', *' -v m="$MIN_FREE_MB" -v u="$MAX_UTIL" '$2 >= m && $3 <= u' | sort -t',' -k2 -n -r \
        | head -"$1" | cut -d',' -f1 | tr -d ' '
}

run_shard() {
    local gpu="$1" log="$OUTPUT_DIR/shard_$(date +%s%N).log"
    echo "  -> GPU $gpu, log: $log"
    docker run --rm \
        --gpus "device=$gpu" \
        -e OMP_NUM_THREADS="$CPUS_PER_SHARD" \
        -e OPENBLAS_NUM_THREADS="$CPUS_PER_SHARD" \
        -e MKL_NUM_THREADS="$CPUS_PER_SHARD" \
        -v "$FRAMES_DIR:/data/frames:ro" \
        -v "$CLAIMS_DIR:/data/claims" \
        -v "$SCRIPT_DIR/cache/paddlex:/root/.paddlex" \
        -v "$SCRIPT_DIR/cache/torch:/root/.cache/torch" \
        "$IMAGE_NAME" \
        --input /data/frames \
        --claims-dir /data/claims \
        > "$log" 2>&1 &
    disown
}

case "${1:-}" in
add)
    gpu="${2:-$(pick_gpus 1)}"
    [[ -z "$gpu" ]] && { echo "TỪ CHỐI: không GPU nào còn >= ${MIN_FREE_MB} MB trống / util <= ${MAX_UTIL}%." >&2; exit 1; }
    echo "== Thêm 1 container =="
    run_shard "$gpu"
    exit 0
    ;;
status)
    total=$(ls "$FRAMES_DIR" | wc -l)
    done_n=$(ls "$CLAIMS_DIR/done" 2>/dev/null | wc -l)
    claimed_n=$(ls "$CLAIMS_DIR/claimed" 2>/dev/null | wc -l)
    echo "$done_n/$total video xong, $claimed_n đã claim (gồm cả đang xử lý dở)."
    exit 0
    ;;
release)
    n=0
    for f in "$CLAIMS_DIR/claimed"/*; do
        [[ -f "$f" ]] || continue
        v="$(basename "$f")"
        [[ -f "$CLAIMS_DIR/done/$v.json" ]] && continue
        rm -f "$f"
        n=$((n + 1))
    done
    echo "đã nhả $n claim dở dang -- container mới/đang chạy sẽ nhận lại."
    exit 0
    ;;
merge)
    python3 -c "
import glob, json
vietocr, origin = [], []
for f in glob.glob('$CLAIMS_DIR/done/*.json'):
    d = json.load(open(f))
    vietocr.extend(d['vietocr'])
    origin.extend(d['paddle_origin'])
json.dump(vietocr, open('$OUTPUT_DIR/output_vietocr.json', 'w'), ensure_ascii=False, indent=2)
json.dump(origin, open('$OUTPUT_DIR/output_paddle_origin.json', 'w'), ensure_ascii=False, indent=2)
print(f'{len(vietocr)} record -> $OUTPUT_DIR/output_vietocr.json + output_paddle_origin.json')
"
    exit 0
    ;;
esac

NSHARDS="${NSHARDS:-8}"
mapfile -t GPUS < <(pick_gpus "$NSHARDS")
if [[ ${#GPUS[@]} -eq 0 ]]; then
    echo "TỪ CHỐI: không GPU nào còn >= ${MIN_FREE_MB} MB trống / util <= ${MAX_UTIL}%." >&2
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader >&2
    exit 1
fi

echo "== Build image $IMAGE_NAME =="
docker build -t "$IMAGE_NAME" "$SCRIPT_DIR"

echo "== Khởi động ${#GPUS[@]} container: GPU ${GPUS[*]} =="
for gpu in "${GPUS[@]}"; do
    run_shard "$gpu"
done
echo "== Đã launch nền. Theo dõi: ./run_shards_batch1.sh status, hoặc tail -f $OUTPUT_DIR/shard_*.log"
echo "== Xong hết thì: ./run_shards_batch1.sh merge =="
