"""Unit test cho DP căn chuỗi của mode chain, có chiết khấu theo khoảng cách
và tách nhiều chuỗi không trùng frame mỗi video."""
from core.align import align_video, chain_score
from core.schemas import FrameRef


def f(idx: int) -> FrameRef:
    return FrameRef(video_id="V1", frame_idx=idx)


def test_chon_chuoi_tang_dan_theo_thoi_gian():
    stages = [
        [(f(100), 0.5), (f(900), 0.9)],   # điểm cao nhất ở frame 900
        [(f(500), 0.5)],
    ]
    # Chọn tham lam sẽ lấy 900 rồi kẹt (500 < 900). DP phải hy sinh điểm ở giai
    # đoạn 1 để giữ được thứ tự thời gian.
    chains = align_video("V1", stages, min_gap=1, max_gap=10000, half_life=100000)
    assert [x.frame_idx for x in chains[0].frames] == [100, 500]


def test_ton_trong_min_gap():
    stages = [[(f(100), 1.0)], [(f(105), 1.0)]]
    # Cách nhau 5 frame < min_gap 12 -> không phải hai khoảnh khắc riêng biệt.
    assert align_video("V1", stages, min_gap=12, max_gap=10000, half_life=1000) == []


def test_ton_trong_max_gap():
    stages = [[(f(0), 1.0)], [(f(99999), 1.0)]]
    assert align_video("V1", stages, min_gap=1, max_gap=1000, half_life=1000) == []


def test_thieu_ung_vien_mot_giai_doan_thi_bo_video():
    # Sai video là toàn bộ truy vấn bằng 0, nên video không đủ giai đoạn phải bị loại.
    assert align_video("V1", [[(f(1), 1.0)], []], min_gap=1, max_gap=100, half_life=1000) == []


def test_diem_gan_bang_tong_khi_half_life_rat_lon():
    # half_life cực lớn -> decay xấp xỉ 1 -> tái hiện hành vi "điểm = tổng" cũ.
    stages = [[(f(0), 0.3)], [(f(50), 0.4)], [(f(100), 0.2)]]
    chains = align_video("V1", stages, min_gap=1, max_gap=1000, half_life=10 ** 9)
    assert abs(chains[0].score - 0.9) < 1e-6


def test_chain_score_chiet_khau_theo_khoang_cach():
    close = [(f(0), 0.5), (f(100), 0.5)]
    far = [(f(0), 0.5), (f(1000), 0.5)]
    assert chain_score(close, half_life=1000) > chain_score(far, half_life=1000)
    assert abs(chain_score(far, half_life=1000) - 1.0 * 0.5 ** (1000 / 1000)) < 1e-9


def test_dp_uu_tien_khoang_cach_gan_khi_diem_ngang_nhau():
    stages = [
        [(f(100), 0.5)],
        [(f(200), 0.5), (f(9000), 0.5)],   # cùng điểm, một gần một xa
    ]
    chains = align_video("V1", stages, min_gap=1, max_gap=100000, half_life=1000)
    assert chains[0].frames[1].frame_idx == 200


def test_nhieu_chuoi_khong_trung_frame_trong_1_video():
    stages = [
        [(f(0), 0.9), (f(1000), 0.9)],
        [(f(100), 0.8), (f(1100), 0.8)],
    ]
    # max_gap=200 chặn mọi cách ghép chéo (0->1100, 1000->100), nên hai chuỗi
    # không tranh nhau frame nào -- cả hai phải được giữ.
    chains = align_video("V1", stages, min_gap=1, max_gap=200, half_life=100000)
    assert len(chains) == 2
    picked = sorted(tuple(fr.frame_idx for fr in c.frames) for c in chains)
    assert picked == [(0, 100), (1000, 1100)]


def test_mot_giai_doan_moi_ung_vien_thanh_mot_chain_rieng():
    # Không có bước chuyển nào -> mỗi ứng viên tự thành một chuỗi 1-frame, sắp
    # theo đúng điểm gốc -- bằng hệt thứ tự mode simi (spec §3.5).
    stages = [[(f(10), 0.5), (f(20), 0.9), (f(30), 0.7)]]
    chains = align_video("V1", stages, min_gap=1, max_gap=100000, half_life=1000)
    assert [c.frames[0].frame_idx for c in chains] == [20, 30, 10]
    assert [round(c.score, 6) for c in chains] == [0.9, 0.7, 0.5]
