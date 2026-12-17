"""Tạo sẵn thumbnail THUMB_WIDTH cho mọi keyframe trong Mongo, gộp mỗi video
một file THUMB_ROOT/<video_id>.pack (xem video.write_thumb_pack). Chạy lại được:
bỏ qua video đã có .pack.

Đọc file có thời hạn: vài keyframe trên NFS treo VĨNH VIỄN khi đọc (stat vẫn
nhanh) — quá hạn thì lấy đúng frame đó bằng decode mp4, ghi tên file hỏng ra
THUMB_ROOT/thumbs_bad.txt. Việc này chủ yếu CHỜ NFS (CPU ~5 ms/ảnh) nên nhiều
thread gần như không tốn thêm CPU — 4 thread đo được không làm chậm người dùng.

    cd services/retrieval_app/backend
    PYTHONPATH=.pydeps:. python3 make_thumbs.py [so_thread]
"""
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2

from config import settings
from core import video
from core.stores.mongo import MongoStore

cv2.setNumThreads(1)
THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
mongo = MongoStore()
bad_log = open(settings.THUMB_ROOT / "thumbs_bad.txt", "a")


def with_timeout(fn, sec=10):
    box = []
    threading.Thread(target=lambda: box.append(fn()), daemon=True).start()
    t = time.time()
    while not box and time.time() - t < sec:
        time.sleep(0.05)
    return box[0] if box else None


def make(video_id):
    out = video.thumb_pack(video_id)
    if out.is_file():
        return "skip"
    items = []
    for frame_idx in frames[video_id]:
        src = mongo.resolve_image_path(video_id, frame_idx)
        if src is None:
            continue
        data = with_timeout(src.read_bytes)
        if data is None:
            got = with_timeout(lambda: video.read_frames(video_id, [frame_idx]), 60)
            bad_log.write("%s\t%s\n" % (src, "mp4" if got else "BO QUA"))
            bad_log.flush()
            if not got:
                continue
            data = got[0][1]
        items.append((frame_idx, video.resize_jpeg(data, settings.THUMB_WIDTH)))
    video.write_thumb_pack(out, items)
    return "done"


frames = defaultdict(set)
for d in mongo.frames.find({}, {"video_id": 1, "frame_idx": 1, "_id": 0}):
    frames[d["video_id"]].add(d["frame_idx"])
frames = {v: sorted(s) for v, s in frames.items()}
todo = [v for v in sorted(frames) if not video.thumb_pack(v).is_file()][int(sys.argv[2]) if len(sys.argv) > 2 else 0::int(sys.argv[3]) if len(sys.argv) > 3 else 1]
print("con %d video" % len(todo), flush=True)
t0 = time.time()
with ThreadPoolExecutor(THREADS) as pool:
    for i, (v, r) in enumerate(zip(todo, pool.map(make, todo)), 1):
        print("%d/%d %s %s %.0fs" % (i, len(todo), v, r, time.time() - t0), flush=True)
