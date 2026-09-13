"""Unit test cho core/video.py::neighbor_indices/hls_dir — không chạm mp4/OpenCV."""
from config import settings
from core.video import hls_dir, neighbor_indices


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


def test_hls_dir_khong_co_playlist_tra_none(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "HLS_ROOT", tmp_path)
    assert hls_dir("K01_V001") is None


def test_hls_dir_co_playlist_tra_dung_thu_muc(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "HLS_ROOT", tmp_path)
    d = tmp_path / "K01_V001"
    d.mkdir()
    (d / "playlist.m3u8").write_text("#EXTM3U")
    assert hls_dir("K01_V001") == d
