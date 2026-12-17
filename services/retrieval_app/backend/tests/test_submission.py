"""Unit test cho validate + export — chốt chặn định dạng trước khi nộp.

Giỏ chỉ giữ ĐÚNG MỘT item (không còn danh sách xếp hạng), nên validate() nhận
`item: Optional[dict]` thay vì `items: List[dict]`.
"""
from submission import export, validate


def test_kis_csv_dung_dinh_dang():
    csv = export.to_csv("kis", [{"video_id": "L21_V013", "frame_idx": 33110}])
    assert csv == "L21_V013,33110\n"


def test_qa_csv_co_answer():
    # Answer luôn quote (khuyến nghị "an toàn nhất" của BTC), video_id/frame_idx
    # không quote vì luôn là chuỗi/số đơn giản.
    csv = export.to_csv("qa", [{"video_id": "L05_V005", "frame_idx": 888, "answer": "màu xanh"}])
    assert csv == 'L05_V005,888,"màu xanh"\n'


def test_trake_csv_trai_phang_frame_ids():
    csv = export.to_csv("trake", [{"video_id": "L10_V010", "frame_ids": [101, 150, 203, 251]}])
    assert csv == "L10_V010,101,150,203,251\n"


def test_khong_co_dong_tieu_de():
    # Header sẽ chiếm vị trí số 1 — nơi đóng góp 1/5 tổng điểm.
    csv = export.to_csv("kis", [{"video_id": "V1", "frame_idx": 1}])
    assert not csv.startswith("video_id")


def test_gio_rong_bi_chan():
    assert validate.blocking(validate.validate("kis", None))


def test_qa_answer_rong_bi_chan():
    issues = validate.validate("qa", {"video_id": "V1", "frame_idx": 1, "answer": "  "})
    assert any("answer rong" in str(i) for i in validate.blocking(issues))


def test_qa_csv_answer_co_dau_ngoac_kep_duoc_escape():
    csv = export.to_csv("qa", [{"video_id": "V1", "frame_idx": 1, "answer": 'nói "chào"'}])
    assert csv == 'V1,1,"nói ""chào"""\n'


def test_trake_khong_bat_buoc_tang_dan():
    issues = validate.validate("trake", {"video_id": "V1", "frame_ids": [100, 50, 200]})
    assert not validate.blocking(issues)


def test_trake_thua_frame_so_voi_so_giai_doan():
    issues = validate.validate("trake", {"video_id": "V1", "frame_ids": [1, 2, 3, 4]}, n_stages=3)
    assert any("chi co 3 giai doan" in str(i) for i in validate.blocking(issues))


def test_trake_trong_o_cuoi_van_nop_duoc():
    for ids in ([10, None, None], [10, 20, None], [10]):
        assert not validate.blocking(validate.validate("trake", {"video_id": "V1", "frame_ids": ids}, n_stages=3))


def test_trake_trong_o_giua_bi_chan():
    issues = validate.validate("trake", {"video_id": "V1", "frame_ids": [10, None, 30]}, n_stages=3)
    assert any("o giua chuoi" in str(i) for i in validate.blocking(issues))


def test_trake_toan_slot_trong_bi_chan():
    issues = validate.validate("trake", {"video_id": "V1", "frame_ids": [None, None, None]}, n_stages=3)
    assert any("chua chon giai doan nao" in str(i) for i in validate.blocking(issues))


def test_trim_tail_chi_cat_duoi():
    assert validate.trim_tail([10, None, None]) == [10]
    assert validate.trim_tail([None, 20]) == [None, 20]


def test_trake_dung_lai_mot_frame_chi_canh_bao():
    issues = validate.validate("trake", {"video_id": "V1", "frame_ids": [10, 10, 20]}, n_stages=3)
    warns = [str(i) for i in issues if not i.blocking]
    assert any("cung mot frame" in w for w in warns)


def test_frame_idx_am_bi_chan():
    assert validate.blocking(validate.validate("kis", {"video_id": "V1", "frame_idx": -1}))


def test_thieu_video_id_bi_chan():
    assert validate.blocking(validate.validate("kis", {"frame_idx": 1}))


def test_trake_chua_chon_giai_doan_nao_bi_chan():
    """Chuỗi rỗng phải chặn: `any([])` là False nên không có check này thì một
    giỏ TRAKE trống lọt qua validate và nộp lên DRES một answers rỗng."""
    issues = validate.validate("trake", {"video_id": "V1", "frame_ids": []})
    assert validate.blocking(issues)
