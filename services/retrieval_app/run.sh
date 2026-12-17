#!/usr/bin/env bash
# MỘT cổng ra ngoài: 8445 = nginx (container rs-nginx, nginx/), phục vụ ui/dist,
# chuyển /frame/* thẳng tới process ảnh 8447 và phần còn lại tới main.py 8449.
# Cùng origin, không CORS, forward SSH một chỗ.
# Chạy ngầm, KHÔNG chết khi đóng terminal hay thoát SSH.
#
#   ./run.sh        khởi động (tự đảm bảo Milvus/Mongo/ES đã lên trước)
#   ./run.sh stop   dừng (KHÔNG đụng tới Milvus/Mongo/ES)
#
# Sửa UI xong PHẢI chạy ./ui/build.sh rồi tải lại trang — bản ở 8445 là build
# tĩnh, không tự cập nhật theo src. Cần HMR thì bật thêm dev server ở 8444:
#   docker compose -f ui/docker-compose.yaml --profile serve up -d ui
#
# Hai process backend (2026-08-21): 8449 (main.py, giữ
# model GPU, phục vụ /search) + 8447 (image_main.py, chỉ /frame/*, KHÔNG GPU).
# Cả hai nghe 0.0.0.0 vì nginx chạy trong Docker rootless, không vào được
# 127.0.0.1 của máy. Tách ra để đọc ảnh/decode mp4 không tranh GIL với /search.
#
# Backend không tự dựng DB — Milvus/Mongo/Elasticsearch là
# stack RIÊNG ở ../indexing, chạy `./run.sh` chỉ tự
# đảm bảo 3 store đó ĐÃ LÊN (docker compose up -d, idempotent — không đụng gì
# nếu đã chạy), KHÔNG đụng tới `api`/`app` của nó (Read API là dịch vụ
# SIBLING tuỳ chọn, tự lùi về Milvus tại chỗ nếu không có — xem §4).
set -euo pipefail
cd "$(dirname "$0")"

ensure_stores() {
  echo "==> Kiểm tra Milvus/Mongo/Elasticsearch (services/indexing)..."
  (cd ../indexing && docker compose up -d etcd minio standalone mongodb elasticsearch)

  local deadline=$((SECONDS + 120)) status
  for name in milvus-standalone app-mongodb app-elasticsearch; do
    while true; do
      status=$(docker inspect --format '{{.State.Health.Status}}' "$name" 2>/dev/null || echo "unknown")
      [ "$status" = "healthy" ] && { echo "==> $name: healthy"; break; }
      if [ "$SECONDS" -ge "$deadline" ]; then
        echo "==> CẢNH BÁO: $name chưa healthy sau 2 phút (status=$status) — vẫn tiếp tục, kiểm /health sau khi lên"
        break
      fi
      sleep 2
    done
  done
}

# Trả MỌI pid giữ cổng (reloader + worker của --reload), không chỉ pid đầu: dừng
# riêng worker thì reloader vẫn giữ cổng mà không đẻ worker mới — backend chết
# câm còn `stop` chờ cổng mãi (gặp thật 2026-09-24).
backend_pid() {
  # `|| true` bắt buộc dưới pipefail: cổng rảnh thì grep không khớp dòng nào
  # (exit 1), không có nó thì `pid=$(backend_pid)` chết theo `set -e` giữa
  # chừng — đúng lý do "./run.sh stop" từng không dừng được gì cả.
  ss -tlnpH 2>/dev/null | grep ':8449' | grep -oP 'pid=\K[0-9]+' | sort -u | xargs || true
}

# Process CHỈ phục vụ /search (nginx chia tải, xem nginx.conf "upstream search"):
# /search tốn ~0,4s CPU Python mỗi lượt và một process chỉ chạy một lượt một lúc
# (GIL), 5 người cùng tìm thì xếp hàng ~2,8s. Không dùng `uvicorn --workers` vì
# WebSocket giỏ hàng (core/ws_hub.py) giữ client trong bộ nhớ từng process.
# cổng:GPU — mỗi process giữ SigLIP + envit5 (~3,3 GB) trên card đó.
SEARCH_WORKERS="${SEARCH_WORKERS:-}"  # vd "8450:0 8451:1"; thêm cổng tương ứng vào upstream search của nginx

search_pids() {
  for w in $SEARCH_WORKERS; do ss -tlnpH 2>/dev/null | grep ":${w%%:*} " | grep -oP 'pid=\K[0-9]+'; done | sort -u | xargs || true
}

image_pid() {
  ss -tlnpH 2>/dev/null | grep ':8447' | grep -oP 'pid=\K[0-9]+' | sort -u | xargs || true
}

if [ "${1:-}" = "stop" ]; then
  pid=$(backend_pid)
  [ -n "$pid" ] && kill $pid && echo "==> Đã dừng backend (pid $pid)" || echo "==> Backend vốn không chạy"
  spid=$(search_pids)
  [ -n "$spid" ] && kill $spid && echo "==> Đã dừng process search phụ (pid $spid)"
  ipid=$(image_pid)
  [ -n "$ipid" ] && kill $ipid && echo "==> Đã dừng image_main (pid $ipid)" || echo "==> image_main vốn không chạy"
  # Uvicorn nhả cổng sau vài giây; không đợi thì `./run.sh stop && ./run.sh`
  # báo "Đã chạy sẵn ở 8449" rồi thoát.
  while [ -n "$(backend_pid)" ] || [ -n "$(image_pid)" ] || [ -n "$(search_pids)" ]; do sleep 1; done
  # Bộ cũ đã mất cổng (restart chồng) không hiện trong ss nhưng vẫn giữ VRAM (gặp thật 2026-09-26).
  pkill -f "$PWD/aic2026" && echo "==> Đã dừng process backend mồ côi" || true
  ./gpu_watch.sh stop
  exit 0
fi

[ -n "$(backend_pid)" ] && { echo "Đã chạy sẵn ở 8449. Dừng bằng ./run.sh stop"; exit 1; }
[ -d ui/dist ] || { echo "Chưa có ui/dist — chạy ./ui/build.sh trước"; exit 1; }

ensure_stores

# Máy dùng chung: nvidia-smi và ps in cmdline[0], chạy thẳng `python3` thì tiến
# trình này lẫn vào hàng chục python khác, người bên cạnh không biết ai giữ VRAM.
# Symlink chứ không phải `exec -a aic2026` vì argv[0] không tra được trong PATH
# làm sys.executable thành rỗng.
ln -sf "$PWD/.venv/bin/python" aic2026
py="$PWD/.venv/bin/python"

# setsid tách hẳn khỏi session của terminal; nohup chặn SIGHUP.
# --timeout-graceful-shutdown: --reload phải tắt worker cũ, mà WebSocket giỏ hàng
# và kết nối proxy /frame/* không bao giờ tự đóng — thiếu cờ này worker kẹt mãi ở
# "Waiting for connections to close" và cả UI chết (gặp thật 2026-09-24).
# Máy dùng chung 40 core: không giới hạn thì torch/BLAS mỗi process tự mở ~40 thread,
# 6 process x 5 người dùng giành CPU với nhau và với người khác. Decode ffmpeg KHÔNG
# giới hạn: đã đo, ít thread chậm 2–4,5×.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd backend
setsid nohup env PYTHONPATH=.pydeps:. "$py" -u -m uvicorn image_main:app \
  --host 0.0.0.0 --port 8447 \
  --reload --reload-include '../.env' --timeout-graceful-shutdown 5 > ../image_backend.log 2>&1 < /dev/null &
setsid nohup env PYTHONPATH=.pydeps:. "$py" -u -m uvicorn main:app \
  --host 0.0.0.0 --port 8449 \
  --reload --reload-include '../.env' --timeout-graceful-shutdown 5 > ../backend.log 2>&1 < /dev/null &
for w in $SEARCH_WORKERS; do
  port=${w%%:*} gpu=${w##*:}
  setsid nohup env PYTHONPATH=.pydeps:. SIGCLIP_GPU_ID=$gpu TRANSLATE_GPU_ID=$gpu "$py" -u -m uvicorn main:app \
    --host 0.0.0.0 --port $port \
    --reload --reload-include '../.env' --timeout-graceful-shutdown 5 > ../backend_$port.log 2>&1 < /dev/null &
done
cd ..

# nginx không dừng theo `./run.sh stop` (giống DB): backend tắt thì nó trả 502.
# Docker rootless không vào được 127.0.0.1 của máy nên nginx gọi backend qua IP LAN.
export BACKEND_HOST="${BACKEND_HOST:-$(hostname -I | awk '{print $1}')}"
[ -f .env ] && export DATA_ROOT="${DATA_ROOT:-$(sed -n 's/^DATA_ROOT=//p' .env)}"
[ -f nginx/tls/server.key ] || { mkdir -p nginx/tls; openssl req -x509 -newkey rsa:2048 -nodes -days 825 -subj "/CN=$BACKEND_HOST" -addext "subjectAltName=IP:$BACKEND_HOST,DNS:localhost" -keyout nginx/tls/server.key -out nginx/tls/server.crt; }
docker compose -f nginx/docker-compose.yaml up -d
echo "==> UI + API: http://localhost:8445 qua nginx (nạp model ~1-2 phút, xem services/retrieval_app/backend.log)"
echo "==> main.py :8449 (+ /search phụ: $SEARCH_WORKERS), process ảnh :8447 (xem backend.log / image_backend.log)"

# Model CHỈ chạy trên GPU (xem config/settings.py::pick_device — không lùi về
# CPU). Máy dùng chung nên VRAM lúc có lúc không; gpu_watch.sh tự poll /warmup
# và nạp model ngay khi có GPU rảnh, không phải đợi user gửi query đầu tiên.
./gpu_watch.sh
