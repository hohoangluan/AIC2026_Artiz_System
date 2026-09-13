"""Unit test cho late fusion. Không chạm DB, không nạp model.

Nhánh chỉ là callable trả list chuỗi, nên toàn bộ tầng gộp điểm test được mà
không cần Milvus/ES — đó chính là lý do `fused_search` nhận callable.
"""
import concurrent.futures

import pytest

from core.errors import RetrievalUnavailable
from core.fusion import fused_search, rrf_fuse

W = {"milvus": 1.0, "ocr": 1.0}


def keys(fused):
    return [k for k, _ in fused]


def branch(result):
    return lambda: result


# ── rrf_fuse ─────────────────────────────────────────────────────────────

def test_mot_nhanh_thi_giu_nguyen_thu_tu_dau_vao():
    out = rrf_fuse({"milvus": ["C", "A", "B"]}, {"milvus": 1.0}, k=60)
    assert keys(out) == ["C", "A", "B"]


def test_frame_chi_co_o_mot_nhanh_van_xuat_hien():
    # Đây là toàn bộ mục đích của fusion: hợp chứ không giao. Giao lại thì đúng
    # bằng hành vi Retrieve-then-Filter cũ.
    out = rrf_fuse({"milvus": ["A"], "ocr": ["Z"]}, W, k=60)
    assert set(keys(out)) == {"A", "Z"}


def test_frame_o_hai_nhanh_thang_frame_cung_hang_o_mot_nhanh():
    out = rrf_fuse({"milvus": ["X", "Y"], "ocr": ["X", "Z"]}, W, k=60)
    assert keys(out)[0] == "X"


def test_ti_le_weight_doi_thi_thu_tu_doi():
    ranked = {"milvus": ["A", "B"], "ocr": ["B", "A"]}
    assert keys(rrf_fuse(ranked, {"milvus": 1.0, "ocr": 0.0}, k=60))[0] == "A"
    assert keys(rrf_fuse(ranked, {"milvus": 0.0, "ocr": 1.0}, k=60))[0] == "B"


def test_nhanh_vang_mat_dong_gop_dung_bang_khong():
    only = rrf_fuse({"milvus": ["A", "B"]}, {"milvus": 1.0, "ocr": 5.0}, k=60)
    both = rrf_fuse({"milvus": ["A", "B"], "ocr": []}, {"milvus": 1.0, "ocr": 5.0}, k=60)
    assert only == both


def test_nhan_moi_weight_cung_mot_he_so_khong_doi_thu_tu():
    ranked = {"milvus": ["A", "B", "C"], "ocr": ["C", "B"]}
    small = keys(rrf_fuse(ranked, {"milvus": 1.0, "ocr": 0.5}, k=60))
    large = keys(rrf_fuse(ranked, {"milvus": 10.0, "ocr": 5.0}, k=60))
    assert small == large


def test_hoa_diem_thi_pha_hoa_tat_dinh():
    # Y và Z cùng ở hạng 2 của đúng một nhánh nên điểm bằng nhau. Thứ tự phải
    # tất định, nếu không cùng một truy vấn trả hai thứ hạng khác nhau.
    out = rrf_fuse({"milvus": ["X", "Y"], "ocr": ["X", "Z"]}, W, k=60)
    assert keys(out) == ["X", "Y", "Z"]


def test_dau_vao_rong_ra_rong():
    assert rrf_fuse({}, {}, k=60) == []


def test_k_nho_hon_thi_thien_ve_hang_nhat_manh_hon():
    ranked = {"milvus": ["A", "B"]}

    def gap(k):
        scores = dict(rrf_fuse(ranked, {"milvus": 1.0}, k=k))
        return scores["A"] - scores["B"]

    assert gap(10) > gap(60)


# ── fused_search ─────────────────────────────────────────────────────────

def test_fused_search_hop_cac_nhanh():
    out = fused_search(
        {"milvus": branch(["A", "B"]), "ocr": branch(["B", "C"])},
        {"milvus": 1.0, "ocr": 1.0},
        k=60,
    )
    assert keys(out) == ["B", "A", "C"]


def test_fused_search_mot_nhanh_trung_voi_rrf_fuse():
    out = fused_search({"milvus": branch(["A", "B"])}, {"milvus": 1.0}, k=60)
    assert out == rrf_fuse({"milvus": ["A", "B"]}, {"milvus": 1.0}, k=60)


def test_fused_search_bao_loi_khi_bat_ky_nhanh_nao_hong():
    def boom():
        raise RuntimeError("elasticsearch is down")

    with pytest.raises(RetrievalUnavailable) as excinfo:
        fused_search(
            {"milvus": branch(["A"]), "ocr": boom}, {"milvus": 1.0, "ocr": 1.0}, k=60
        )
    assert "ocr" in str(excinfo.value)


def test_fused_search_ke_ten_moi_nhanh_hong():
    def boom():
        raise RuntimeError("down")

    with pytest.raises(RetrievalUnavailable) as excinfo:
        fused_search({"ocr": boom, "asr": boom}, {"ocr": 1.0, "asr": 1.0}, k=60)
    assert "ocr" in str(excinfo.value) and "asr" in str(excinfo.value)


def test_fused_search_khong_nhanh_nao_ra_rong():
    assert fused_search({}, {}, k=60) == []


def test_fused_search_coi_huy_la_that_bai():
    # CancelledError không thuộc Exception. Bắt bằng `except Exception` thì nó
    # lọt vào rrf_fuse dưới dạng "kết quả" và ném TypeError thay vì 503.
    def cancelled():
        raise concurrent.futures.CancelledError()

    with pytest.raises(RetrievalUnavailable) as excinfo:
        fused_search(
            {"milvus": branch(["A"]), "ocr": cancelled}, {"milvus": 1.0, "ocr": 1.0}, k=60
        )
    assert "ocr" in str(excinfo.value)
