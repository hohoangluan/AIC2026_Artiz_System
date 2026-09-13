"""Đọc frame GỐC trực tiếp từ file mp4.

Đây là phần quyết định điểm temporal. Keyframe được trích rất thưa (L21_V001:
307 keyframe cho 37.716 frame, ~1 keyframe mỗi 123 frame) trong khi khoảng đúng
của đề thường dưới 10 frame với TRAKE. Nên gần như chắc chắn keyframe không rơi
đúng khoảnh khắc cần nộp — phải cho phép nhích quanh nó.
"""
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import settings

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
# 3 thread thay vì 1: mỗi người dùng đang soi một video khác nhau, mà
# `_decode_lock` đã serialize theo video nên các video khác nhau chạy song song
# thật. Pool 1 thread thì người thứ hai xếp hàng sau người thứ nhất.
_WARM_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="framewarm")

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
    p = settings.VIDEO_ROOT / ("%s.mp4" % video_id)
    return p if p.exists() else None


def hls_dir(video_id: str) -> Optional[Path]:
    """Thư mục HLS build sẵn của video_id, hoặc None nếu chưa có trong bộ HLS."""
    p = settings.HLS_ROOT / video_id
    return p if (p / "playlist.m3u8").exists() else None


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
    p = video_path(video_id)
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
    """Lấy JPEG của một frame, có cache và double-checked lock."""
    hit = _cache_get(video_id, frame_idx)
    if hit is not None:
        return hit

    lock = _decode_lock(video_id)
    with lock:
        hit = _cache_get(video_id, frame_idx)
        if hit is not None:
            return hit

        with _CACHE_LOCK:
            active_idxs = _ACTIVE_WINDOWS.get(video_id, [])

        if active_idxs and frame_idx in active_idxs:
            wanted = set(active_idxs)
        else:
            wanted = {frame_idx}

        missing = [i for i in wanted if _cache_get(video_id, i) is None]
        if not missing:
            missing = [frame_idx]

        decoded = _decode_sequential(video_id, set(missing))
        if decoded:
            _cache_put([(video_id, i, b) for i, b in decoded])

        return _cache_get(video_id, frame_idx)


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
    with _THUMB_CACHE_LOCK:
        if key in _THUMB_CACHE:
            _THUMB_CACHE.move_to_end(key)
            return _THUMB_CACHE[key]

    img = cv2.imdecode(np.frombuffer(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return source
    h, w = img.shape[:2]
    if w > max_width:
        img = cv2.resize(img, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    data = buf.tobytes() if ok else source

    with _THUMB_CACHE_LOCK:
        _THUMB_CACHE[key] = data
        _THUMB_CACHE.move_to_end(key)
        while len(_THUMB_CACHE) > _THUMB_CACHE_MAX:
            _THUMB_CACHE.popitem(last=False)
    return data


def warm_window(video_id: str, indices: List[int], client: str = "") -> None:
    """Nạp trước cả lưới frame vào cache, chạy nền, không chặn ai.

    `client` là danh tính người đang hover (UI gửi xuống). Nó chỉ dùng để biết
    job nào của ai mà huỷ cho đúng — xem `_WARM_TOKENS`.
    """
    with _CACHE_LOCK:
        _ACTIVE_WINDOWS[video_id] = list(indices)
        token = _WARM_TOKENS.get(client, 0) + 1
        _WARM_TOKENS[client] = token

    todo = [i for i in indices if _cache_get(video_id, i) is None]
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
        todo = [i for i in indices if _cache_get(video_id, i) is None]
        if todo:
            decoded = _decode_sequential(video_id, set(todo), client, token)
            _cache_put([(video_id, i, b) for i, b in decoded])
    except Exception as e:
        print("[video] nap truoc that bai %s: %s" % (video_id, e))
    finally:
        lock.release()


def _decode_sequential(
    video_id: str, wanted: set, client: Optional[str] = None, token: Optional[int] = None
) -> List[Tuple[int, bytes]]:
    """Đọc tuần tự từ frame nhỏ nhất tới lớn nhất, chỉ encode những frame cần.

    `client`/`token` chỉ có ở đường nạp nền: job đã chạy dở mà CHÍNH người đó đã
    hover sang chỗ khác thì bỏ ngang, trả về phần đã decode. Không bỏ ngang được
    thì một lượt hover lỡ tay vẫn giữ thread và lock decode gần một giây.
    """
    path = video_path(video_id)
    if path is None or not wanted:
        return []

    lo, hi = min(wanted), max(wanted)
    cap = cv2.VideoCapture(str(path))
    out = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        for i in range(lo, hi + 1):
            if token is not None and token != _WARM_TOKENS.get(client):
                break
            ok, frame = cap.read()
            if not ok:
                break
            if i not in wanted:
                continue
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                out.append((i, buf.tobytes()))
    finally:
        cap.release()
    return out
