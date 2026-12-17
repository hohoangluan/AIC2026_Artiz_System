"""Unit test cho core/video.py::neighbor_indices — không chạm mp4/OpenCV."""
from core.video import neighbor_indices


def test_center_luon_co_mat_khi_khong_bi_kep_bien():
    idxs = neighbor_indices(center=500, before=120, after=120, step=10, total=None)
    assert 500 in idxs


def test_center_luon_co_mat_khi_bien_duoi_bi_kep_ve_0():
    """Bug thật: center=15, before=120 -> lo bị kẹp về 0 thay vì -105. Trước
    khi sửa, range(0, hi+1, 10) = [0,10,20,...] không chứa 15, nên bấm đúng
    keyframe 15 lại focus nhầm sang frame 20 trong ShotViewer."""
    idxs = neighbor_indices(center=15, before=120, after=120, step=10, total=None)
    assert 15 in idxs


def test_center_luon_co_mat_voi_moi_step_nut_bam():
    for step in (10, 30):
        for center in (0, 3, 15, 47, 119, 120, 121, 500):
            assert center in neighbor_indices(center, before=120, after=120, step=step, total=None)


def test_buoc_nhay_dung_step_tinh_tu_center():
    idxs = neighbor_indices(center=15, before=120, after=120, step=10, total=None)
    assert idxs == list(range(5, 136, 10))


def test_cat_ve_bien_tren_theo_total():
    idxs = neighbor_indices(center=95, before=120, after=120, step=10, total=100)
    assert max(idxs) < 100
    assert 95 in idxs


def test_before_after_bat_doi_xung():
    """before nhỏ, after lớn — đúng ca UI dùng: tải chủ yếu về SAU center."""
    idxs = neighbor_indices(center=500, before=120, after=1000, step=10, total=None)
    assert min(idxs) >= 500 - 120
    assert max(idxs) <= 500 + 1000
    assert 500 in idxs


def test_after_0_chi_tra_ve_center_tro_ve_sau():
    idxs = neighbor_indices(center=500, before=0, after=50, step=10, total=None)
    assert min(idxs) == 500



def _jpeg(w=1280, h=720):
    import cv2
    import numpy as np

    return cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))[1].tobytes()


def test_thumbnail_tao_san_giong_het_ban_resize_luc_chay():
    """make_thumbs.py ghi resize_jpeg(); route cũ trả get_thumbnail(). Lệch nhau
    thì ảnh lưới đổi tuỳ video đã có thumbnail tạo sẵn hay chưa."""
    from core.video import get_thumbnail, resize_jpeg

    src = _jpeg()
    assert get_thumbnail("T_V001", 1, 480, src) == resize_jpeg(src, 480)


def test_frame_image_tra_thumbnail_tao_san_khong_dung_mongo(tmp_path, monkeypatch):
    from config import settings
    from core import video
    from routers.inspect import frame_image

    monkeypatch.setattr(settings, "THUMB_ROOT", tmp_path)
    video.write_thumb_pack(video.thumb_pack("T_V001"), [(3, b"ba"), (7, b"bay"), (40, b"bon muoi")])

    class Boom:
        def __getattr__(self, name):
            raise AssertionError("khong duoc cham Mongo khi da co thumbnail")

    ctx = type("Ctx", (), {"mongo": Boom()})()
    for idx, want in ((3, b"ba"), (7, b"bay"), (40, b"bon muoi")):
        assert frame_image("T_V001", idx, w=settings.THUMB_WIDTH, ctx=ctx).body == want


def test_frame_image_thieu_thumbnail_thi_resize_nhu_cu(tmp_path, monkeypatch):
    from config import settings
    from routers.inspect import frame_image

    monkeypatch.setattr(settings, "THUMB_ROOT", tmp_path)
    src = tmp_path / "kf.jpg"
    src.write_bytes(_jpeg())

    class Mongo:
        def resolve_image_path(self, video_id, frame_idx):
            return src

    ctx = type("Ctx", (), {"mongo": Mongo()})()
    # pack của video có nhưng thiếu đúng frame này (frame lân cận, không phải keyframe)
    from core import video

    video.write_thumb_pack(video.thumb_pack("T_V002"), [(3, b"ba")])
    r = frame_image("T_V002", 7, w=settings.THUMB_WIDTH, ctx=ctx)
    from core.video import resize_jpeg

    assert r.body == resize_jpeg(src.read_bytes(), settings.THUMB_WIDTH)


def test_grid_thumb_tra_ngay_khi_anh_vao_cache_du_khoa_decode_dang_bi_giu():
    """Job nạp nền giữ khoá suốt cả cửa sổ; ảnh đã decode xong phải trả về ngay,
    không đợi job decode hết vài nghìn frame còn lại."""
    import threading
    import time

    from config import settings
    from core import video

    lock = video._decode_lock("T_LOCK")
    lock.acquire()
    got = {}
    t = threading.Thread(target=lambda: got.update(v=video.get_grid_thumb("T_LOCK", 5)))
    t.start()
    time.sleep(0.2)
    assert t.is_alive()
    video._thumb_put(("T_LOCK", 5, settings.THUMB_WIDTH), b"thumb5")
    t.join(timeout=1)
    lock.release()
    assert got.get("v") == b"thumb5"


def _video(tmp_path, monkeypatch, n=12):
    import cv2
    import numpy as np

    from core import video

    path = tmp_path / "T_DEC.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for i in range(n):
        w.write(np.full((720, 1280, 3), i * 20, np.uint8))
    w.release()
    monkeypatch.setattr(video, "video_path", lambda vid: path)
    return video


def test_decode_chi_lam_thumbnail_cho_frame_can(tmp_path, monkeypatch):
    """Nạp nền không encode JPEG gốc (chỉ ZoomView cần, get_jpeg seek riêng)."""
    import cv2
    import numpy as np

    from config import settings

    video = _video(tmp_path, monkeypatch)
    video._decode_sequential("T_DEC", {3, 9})
    for i in (3, 9):
        thumb = video._THUMB_CACHE[("T_DEC", i, settings.THUMB_WIDTH)]
        img = cv2.imdecode(np.frombuffer(thumb, np.uint8), 1)
        assert img.shape[1] == settings.THUMB_WIDTH
        assert abs(int(img.mean()) - i * 20) <= 3, "grab() bỏ qua lệch frame"
        assert video._cache_get("T_DEC", i) is None
    assert ("T_DEC", 4, settings.THUMB_WIDTH) not in video._THUMB_CACHE


def test_get_jpeg_seek_dung_frame_khong_cho_khoa_decode(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    video = _video(tmp_path, monkeypatch)
    lock = video._decode_lock("T_DEC")
    lock.acquire()
    try:
        img = cv2.imdecode(np.frombuffer(video.get_jpeg("T_DEC", 7), np.uint8), 1)
    finally:
        lock.release()
    assert img.shape[1] == 1280
    assert abs(int(img.mean()) - 140) <= 3
