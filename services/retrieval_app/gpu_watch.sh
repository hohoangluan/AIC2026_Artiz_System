#!/usr/bin/env bash
# Canh GPU rảnh rồi tự nạp model lên GPU — máy dùng chung nên VRAM lúc có lúc
# không. Backend (xem core/models/siglip.py + config/settings.py) cố tình
# KHÔNG lùi về CPU nữa: encode trên CPU khi máy đang bị pipeline khác chiếm
# hết 40 core (load average từng thấy >300) chậm hơn GPU hàng chục lần, coi
# như treo. Script này poll /warmup mỗi ${GPU_WATCH_INTERVAL:-20}s; hễ có GPU
# đủ VRAM (ngưỡng MIN_FREE_VRAM_MB, mặc định 2500MB) là model tự nạp lên đó
# ngay, không phải đợi user gửi query đầu tiên chịu độ trễ nạp ~1-2 phút.
#
#   ./gpu_watch.sh        chạy ngầm
#   ./gpu_watch.sh stop   dừng
#
# run.sh tự gọi script này — không cần chạy tay trừ khi ./run.sh không được dùng.
set -euo pipefail
cd "$(dirname "$0")"

PIDFILE=.gpu_watch.pid
URL=${GPU_WATCH_URL:-http://localhost:8449/warmup}
INTERVAL=${GPU_WATCH_INTERVAL:-20}
IDLE_INTERVAL=${GPU_WATCH_IDLE_INTERVAL:-300}

if [ "${1:-}" = "stop" ]; then
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    kill "$(cat "$PIDFILE")"
    echo "==> Đã dừng gpu_watch (pid $(cat "$PIDFILE"))"
  else
    echo "==> Vốn không chạy"
  fi
  rm -f "$PIDFILE"
  exit 0
fi

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "==> gpu_watch đã chạy sẵn (pid $(cat "$PIDFILE"))"
  exit 0
fi

setsid nohup bash -c "
  while true; do
    resp=\$(curl -s -m 10 '$URL' || echo '{\"ready\":false,\"detail\":\"khong goi duoc /warmup\"}')
    if echo \"\$resp\" | grep -q '\"ready\":[ ]*true'; then
      echo \"[gpu_watch] \$(date '+%F %T') model da o GPU: \$resp\"
      sleep $IDLE_INTERVAL
    else
      echo \"[gpu_watch] \$(date '+%F %T') cho GPU ranh: \$resp\"
      sleep $INTERVAL
    fi
  done
" > gpu_watch.log 2>&1 < /dev/null &
echo $! > "$PIDFILE"
echo "==> gpu_watch chạy ngầm (pid $!), log ở services/retrieval_app/gpu_watch.log"
