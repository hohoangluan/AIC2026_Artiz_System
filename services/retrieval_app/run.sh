#!/usr/bin/env bash
# MỘT cổng ra ngoài: 8445 phục vụ cả UI lẫn API.
# Backend mount ui/dist ở "/", nên cùng origin, không CORS, forward SSH một chỗ.
# Chạy ngầm, KHÔNG chết khi đóng terminal hay thoát SSH.
#
#   ./run.sh        khởi động
#   ./run.sh stop   dừng
#
# Sửa UI xong PHẢI chạy ./ui/build.sh rồi tải lại trang — bản ở 8445 là build
# tĩnh, không tự cập nhật theo src. Cần HMR thì bật thêm dev server ở 8444:
#   docker compose -f ui/docker-compose.yaml --profile serve up -d ui
#
# Hai process backend (2026-08-21, xem AGENTS.md §3.4/§4): 8445 (main.py, giữ
# model GPU, phục vụ /search) + 8447 (image_main.py, chỉ /frame/*, KHÔNG GPU,
# chỉ nghe 127.0.0.1). main.py proxy /frame/* sang 8447 nên UI/SSH forward
# không đổi gì — vẫn đúng một cổng 8445. Tách ra để đọc ảnh/decode mp4 không
# còn tranh GIL với /search CPU-bound.
set -euo pipefail
cd "$(dirname "$0")"

backend_pid() {
  ss -tlnpH 2>/dev/null | grep ':8445' | grep -oP 'pid=\K[0-9]+' | head -1
}

image_pid() {
  ss -tlnpH 2>/dev/null | grep ':8447' | grep -oP 'pid=\K[0-9]+' | head -1
}

if [ "${1:-}" = "stop" ]; then
  pid=$(backend_pid)
  [ -n "$pid" ] && kill "$pid" && echo "==> Đã dừng backend (pid $pid)" || echo "==> Backend vốn không chạy"
  ipid=$(image_pid)
  [ -n "$ipid" ] && kill "$ipid" && echo "==> Đã dừng image_main (pid $ipid)" || echo "==> image_main vốn không chạy"
  # Uvicorn nhả cổng sau vài giây; không đợi thì `./run.sh stop && ./run.sh`
  # (cách restart ghi trong AGENTS.md) báo "Đã chạy sẵn ở 8445" rồi thoát.
  while [ -n "$(backend_pid)" ] || [ -n "$(image_pid)" ]; do sleep 1; done
  ./gpu_watch.sh stop
  exit 0
fi

[ -n "$(backend_pid)" ] && { echo "Đã chạy sẵn ở 8445. Dừng bằng ./run.sh stop"; exit 1; }
[ -d ui/dist ] || { echo "Chưa có ui/dist — chạy ./ui/build.sh trước"; exit 1; }

# Máy dùng chung: nvidia-smi và ps in cmdline[0], chạy thẳng `python3` thì tiến
# trình này lẫn vào hàng chục python khác, người bên cạnh không biết ai giữ VRAM.
# Symlink chứ không phải `exec -a aic2026` vì argv[0] không tra được trong PATH
# làm sys.executable thành rỗng.
ln -sf "$(command -v python3)" aic2026
py="$PWD/aic2026"

# setsid tách hẳn khỏi session của terminal; nohup chặn SIGHUP.
cd backend
setsid nohup env PYTHONPATH=.pydeps:. "$py" -u -m uvicorn image_main:app \
  --host 127.0.0.1 --port 8447 > ../image_backend.log 2>&1 < /dev/null &
setsid nohup env PYTHONPATH=.pydeps:. "$py" -u -m uvicorn main:app \
  --host 0.0.0.0 --port 8445 > ../backend.log 2>&1 < /dev/null &
cd ..

echo "==> UI + API: http://localhost:8445  (nạp model ~1-2 phút, xem backend.log)"
echo "==> Process ảnh: 127.0.0.1:8447 (nội bộ, xem image_backend.log)"

# Model CHỈ chạy trên GPU (xem config/settings.py::pick_device — không lùi về
# CPU). Máy dùng chung nên VRAM lúc có lúc không; gpu_watch.sh tự poll /warmup
# và nạp model ngay khi có GPU rảnh, không phải đợi user gửi query đầu tiên.
./gpu_watch.sh
