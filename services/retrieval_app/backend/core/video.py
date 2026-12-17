"""Đọc frame GỐC trực tiếp từ file mp4.

Đây là phần quyết định điểm temporal. Keyframe được trích rất thưa (L21_V001:
307 keyframe cho 37.716 frame, ~1 keyframe mỗi 123 frame) trong khi khoảng đúng
của đề thường dưới 10 frame với TRAKE. Nên gần như chắc chắn keyframe không rơi
đúng khoảnh khắc cần nộp — phải cho phép nhích quanh nó.
"""
import json
import os
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import settings

cv2.setNumThreads(2)

# Cache JPEG đã encode, khoá theo (video_id, frame_idx).
_CACHE: "OrderedDict[Tuple[str, int], bytes]" = OrderedDict()
_CACHE_MAX = 800            # ~80 MB ở 100 KB/ảnh
_CACHE_LOCK = threading.Lock()

# Cache thumbnail đã resize, khoá theo (video_id, frame_idx, max_width) — riêng
# với _CACHE vì ảnh gốc keyframe là 1280x720 (~100-300 KB), nặng hơn nhiều so
# với ô lưới thực tế hiển thị (~300px). Ảnh nhỏ hơn nên trần cao hơn hẳn _CACHE.
_THUMB_CACHE: "OrderedDict[Tuple[str, int, int], bytes]" = OrderedDict()
_THUMB_CACHE_MAX = 4000
_THUMB_CACHE_LOCK = threading.Lock()
_DECODE_LOCKS: Dict[str, threading.Lock] = {}
_ACTIVE_WINDOWS: Dict[str, List[int]] = {}
_FRAME_COUNT_CACHE: Dict[str, int] = {}
# Một thread mỗi người dùng (5 người): `_decode_lock` đã serialize theo video nên
# các video khác nhau chạy song song thật. 3 thread thì 2 người sau xếp hàng
# (đo 2026-09-25, 5 người cùng mở: 2 người chậm ~2,4s so với ~1,1s).
_WARM_POOL = ThreadPoolExecutor(max_workers=5, thread_name_prefix="framewarm")

# Token "lượt hover mới nhất" tách RIÊNG theo client, không còn một biến toàn cục.
# Một biến chung thì hover của người B huỷ luôn job nạp trước của người A —
# 5 người dùng cùng lúc là pre-warm coi như tắt hẳn. Khoá theo video thì lại hỏng
# đường ngược lại: một người rê chuột qua N kết quả của N video khác nhau sẽ xếp
# đủ N job không cái nào huỷ cái nào, đúng lại cái nó sinh ra để chặn (đo trước
# đây: 1,6s so với 0,9s khi không pre-warm). Client mới là ranh giới đúng.
_WARM_TOKENS: Dict[str, int] = {}


def _cache_get(video_id: str, frame_idx: int) -> Optional[bytes]:
    with _CACHE_LOCK:
        key = (video_id, frame_idx)
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    return None


def _cache_put(items: List[Tuple[str, int, bytes]]) -> None:
    with _CACHE_LOCK:
        for video_id, frame_idx, data in items:
            _CACHE[(video_id, frame_idx)] = data
            _CACHE.move_to_end((video_id, frame_idx))
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)


def _decode_lock(video_id: str) -> threading.Lock:
    with _CACHE_LOCK:
        return _DECODE_LOCKS.setdefault(video_id, threading.Lock())


def image_url(video_id: str, frame_idx: int) -> str:
    """URL ảnh của một frame. Trỏ vào /frame/image vì backend không phục vụ
    thư mục keyframe: image_path trong Mongo tương đối với hai gốc khác nhau
    (xem settings.KEYFRAME_ROOTS) nên không mount tĩnh được."""
    return "/frame/image?video_id=%s&frame_idx=%d" % (video_id, frame_idx)


def video_path(video_id: str) -> Optional[Path]:
    # N001-N100 (camera giao thông) là .mov, còn lại .mp4
    return next((p for root in settings.VIDEO_ROOTS for ext in (".mp4", ".mov")
                 if (p := root / (video_id + ext)).exists()), None)


def playback_path(video_id: str) -> Optional[Path]:
    p = settings.PLAYBACK_ROOT / (video_id + ".mp4")
    return p if p.exists() else video_path(video_id)


def frame_count(video_id: str) -> Optional[int]:
    with _CACHE_LOCK:
        if video_id in _FRAME_COUNT_CACHE:
            return _FRAME_COUNT_CACHE[video_id]

    p = video_path(video_id)
    if p is None:
        return None
    cap = cv2.VideoCapture(str(p))
    try:
        cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if cnt > 0:
            with _CACHE_LOCK:
                _FRAME_COUNT_CACHE[video_id] = cnt
        return cnt
    finally:
        cap.release()


def read_frames(video_id: str, indices: List[int]) -> List[Tuple[int, bytes]]:
    """Đọc các frame theo chỉ số gốc, trả list (frame_idx, jpeg_bytes)."""
    p = playback_path(video_id)
    if p is None:
        return []

    cap = cv2.VideoCapture(str(p))
    out = []
    try:
        for idx in sorted(set(indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                out.append((idx, buf.tobytes()))
    finally:
        cap.release()
    return out


def neighbor_indices(center: int, before: int, after: int, step: int, total: Optional[int]) -> List[int]:
    """Sinh danh sách chỉ số frame quanh một tâm, đã cắt về biên hợp lệ.

    `before`/`after` bất đối xứng (UI tải chủ yếu về SAU center) — xem
    AGENTS.md §3.6. Bước nhảy neo vào CHÍNH `center`, không neo vào `lo` —
    nếu neo vào `lo` thì gần đầu video (biên dưới bị kẹp về 0) lệch pha step
    so với `center`, danh sách có thể bỏ sót đúng `center`. Bấm một keyframe
    rồi ShotViewer focus nhầm sang frame lân cận (thấy thật với
    center < before) là hệ quả của bug này.
    """
    step = max(1, step)
    lo = max(0, center - before)
    hi = center + after
    if total is not None:
        hi = min(hi, total - 1)
    start = lo + (center - lo) % step
    return list(range(start, hi + 1, step))


def get_jpeg(video_id: str, frame_idx: int) -> Optional[bytes]:
    """JPEG GỐC của một frame (ZoomView, tìm bằng ảnh). Seek thẳng tới frame (~0,1s),
    không chờ khoá decode: nạp nền chỉ làm thumbnail lưới nên không bao giờ lấp
    cache này. Seek khớp từng pixel với đọc tuần tự (đo 2026-09-25, 40 mẫu L/M/N/S)."""
    hit = _cache_get(video_id, frame_idx)
    if hit is None:
        got = read_frames(video_id, [frame_idx])
        if not got:
            return None
        hit = got[0][1]
        _cache_put([(video_id, frame_idx, hit)])
    return hit


def get_grid_thumb(video_id: str, frame_idx: int) -> Optional[bytes]:
    """Thumbnail lưới (THUMB_WIDTH) của một frame lân cận, decode từ mp4."""
    key = (video_id, frame_idx, settings.THUMB_WIDTH)
    hit = _thumb_get(key)
    if hit is not None:
        return hit

    # Job nạp nền giữ khoá suốt cả cửa sổ (có thể vài nghìn frame) nhưng đẩy
    # từng ảnh vào cache ngay khi decode xong — chờ khoá thì ảnh đầu tiên cũng
    # phải đợi hết cửa sổ, nên vừa chờ vừa tra cache.
    # Chờ khoá có hạn: mỗi request đang chờ giữ một slot threadpool (40), chờ mãi thì
    # một video decode chậm (NFS nghẽn) làm đứng mọi ảnh của mọi người (2026-09-26).
    lock = _decode_lock(video_id)
    deadline = time.monotonic() + 5
    while not lock.acquire(timeout=0.05):
        hit = _thumb_get(key)
        if hit is not None:
            return hit
        if time.monotonic() > deadline:
            got = read_frames(video_id, [frame_idx])
            if not got:
                return None
            hit = resize_jpeg(got[0][1], settings.THUMB_WIDTH)
            _thumb_put(key, hit)
            return hit
    try:
        hit = _thumb_get(key)
        if hit is not None:
            return hit

        with _CACHE_LOCK:
            active_idxs = _ACTIVE_WINDOWS.get(video_id, [])
        wanted = {frame_idx}
        if frame_idx in active_idxs:
            wanted |= {i for i in active_idxs if _thumb_get((video_id, i, settings.THUMB_WIDTH)) is None}
        _decode_sequential(video_id, wanted)
        return _thumb_get(key)
    finally:
        lock.release()


def _encode_small(img: np.ndarray, max_width: int) -> bytes:
    h, w = img.shape[:2]
    if w > max_width:
        img = cv2.resize(img, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])[1].tobytes()


def resize_jpeg(source: bytes, max_width: int) -> bytes:
    img = cv2.imdecode(np.frombuffer(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    return source if img is None else _encode_small(img, max_width)


# Thumbnail tạo sẵn gộp MỘT file mỗi video: [jpeg...][index json][8 byte độ dài
# index]. Không để mỗi ảnh một file vì NFS repo mất ~1,3s cho mỗi lần tạo file
# nhỏ (đo 2026-09-24) — 195k file là hơn 2 ngày, 873 file là ~20 phút.
_THUMB_INDEX: Dict[str, Dict[int, Tuple[int, int]]] = {}


def thumb_pack(video_id: str) -> Path:
    return settings.THUMB_ROOT / ("%s.pack" % video_id)


def write_thumb_pack(path: Path, items: List[Tuple[int, bytes]]) -> None:
    index, off = {}, 0
    for frame_idx, data in items:
        index[frame_idx] = (off, len(data))
        off += len(data)
    meta = json.dumps(index).encode()
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        for _, data in items:
            f.write(data)
        f.write(meta)
        f.write(struct.pack("<Q", len(meta)))
    os.replace(tmp, path)


def read_thumb(video_id: str, frame_idx: int) -> Optional[bytes]:
    path = thumb_pack(video_id)
    index = _THUMB_INDEX.get(video_id)
    if index is None:
        if not path.is_file():
            return None
        with open(path, "rb") as f:
            f.seek(-8, os.SEEK_END)
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(-8 - n, os.SEEK_END)
            index = {int(k): tuple(v) for k, v in json.loads(f.read(n)).items()}
        _THUMB_INDEX[video_id] = index
    if frame_idx not in index:
        return None
    off, n = index[frame_idx]
    with open(path, "rb") as f:
        f.seek(off)
        return f.read(n)


def get_thumbnail(video_id: str, frame_idx: int, max_width: int, source: bytes) -> bytes:
    """Resize JPEG `source` về tối đa `max_width`, cache riêng theo
    (video_id, frame_idx, max_width).

    Lưới có thể hiện tới hàng trăm ảnh cùng lúc (ALL KEYFRAMES — đo thật
    2026-08-21: video 388 keyframe, mỗi ảnh gốc 1280x720/100-300KB trong khi ô
    lưới chỉ rộng ~300px) — phần lớn băng thông tải về là pixel không ai nhìn
    thấy, càng nặng khi UI mở qua SSH forward. Không resize source đã nhỏ hơn
    max_width (`INTER_AREA` chỉ dùng để THU nhỏ, phóng to làm mờ vô ích).
    """
    key = (video_id, frame_idx, max_width)
    hit = _thumb_get(key)
    if hit is not None:
        return hit

    data = resize_jpeg(source, max_width)
    _thumb_put(key, data)
    return data


def _thumb_get(key: Tuple[str, int, int]) -> Optional[bytes]:
    with _THUMB_CACHE_LOCK:
        if key in _THUMB_CACHE:
            _THUMB_CACHE.move_to_end(key)
            return _THUMB_CACHE[key]
    return None


def _thumb_put(key: Tuple[str, int, int], data: bytes) -> None:
    with _THUMB_CACHE_LOCK:
        _THUMB_CACHE[key] = data
        _THUMB_CACHE.move_to_end(key)
        while len(_THUMB_CACHE) > _THUMB_CACHE_MAX:
            _THUMB_CACHE.popitem(last=False)


def warm_window(video_id: str, indices: List[int], client: str = "") -> None:
    """Nạp trước cả lưới frame vào cache, chạy nền, không chặn ai.

    `client` là danh tính người đang hover (UI gửi xuống). Nó chỉ dùng để biết
    job nào của ai mà huỷ cho đúng — xem `_WARM_TOKENS`.
    """
    with _CACHE_LOCK:
        _ACTIVE_WINDOWS[video_id] = list(indices)
        token = _WARM_TOKENS.get(client, 0) + 1
        _WARM_TOKENS[client] = token

    todo = [i for i in indices if _thumb_get((video_id, i, settings.THUMB_WIDTH)) is None]
    if todo:
        _WARM_POOL.submit(_warm, video_id, todo, client, token)


def _warm(video_id: str, indices: List[int], client: str, token: int) -> None:
    # Hover lướt qua N kết quả sẽ xếp N job vào pool. Chỉ cửa sổ được hover GẦN
    # NHẤT *của chính người đó* là thứ họ sắp bấm; các job cũ mà vẫn chạy thì
    # giành mất thread và lock decode, khiến bấm vào còn chậm hơn lúc không có
    # pre-warm (đo được: 1,6s so với 0,9s).
    with _CACHE_LOCK:
        if token != _WARM_TOKENS.get(client):
            return

    lock = _decode_lock(video_id)
    if not lock.acquire(blocking=False):
        return
    try:
        todo = [i for i in indices if _thumb_get((video_id, i, settings.THUMB_WIDTH)) is None]
        if todo:
            _decode_sequential(video_id, set(todo), client, token)
    except Exception as e:
        print("[video] nap truoc that bai %s: %s" % (video_id, e))
    finally:
        lock.release()


def _decode_sequential(
    video_id: str, wanted: set, client: Optional[str] = None, token: Optional[int] = None
) -> None:
    """Đọc tuần tự từ frame nhỏ nhất tới lớn nhất, chỉ làm thumbnail lưới cho frame cần.

    Frame không cần thì `grab()` (bỏ qua bước đổi YUV→BGR), và không encode JPEG
    gốc — ảnh gốc chỉ ZoomView cần, `get_jpeg` seek riêng. Đo 2026-09-25, cửa sổ
    1.120 frame step 10: 1,8s → 1,0s.

    `client`/`token` chỉ có ở đường nạp nền: job đã chạy dở mà CHÍNH người đó đã
    hover sang chỗ khác thì bỏ ngang. Không bỏ ngang được thì một lượt hover lỡ
    tay vẫn giữ thread và lock decode gần một giây.
    """
    # Bản 720p (nếu có) chứ không phải gốc: OpenCV không giải mã nổi AV1 của S* (lỗi nửa số frame), và
    # batch2 gốc 1080p giải mã chậm gần gấp đôi. Bản 720p khớp từng frame với gốc (đo PSNR), chỉ dư ~5
    # frame ở CUỐI — nên frame_count() vẫn đọc gốc.
    path = playback_path(video_id)
    if path is None or not wanted:
        return

    lo, hi = min(wanted), max(wanted)
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        for i in range(lo, hi + 1):
            if token is not None and token != _WARM_TOKENS.get(client):
                break
            if i not in wanted:
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            _thumb_put((video_id, i, settings.THUMB_WIDTH), _encode_small(frame, settings.THUMB_WIDTH))
    finally:
        cap.release()
