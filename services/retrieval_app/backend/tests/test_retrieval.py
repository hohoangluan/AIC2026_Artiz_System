"""Unit test cho logic gộp/lọc kết quả. Không chạm DB, không nạp model."""
from core.retrieval import soft_intersect
from core.schemas import FrameRef


def f(video: str, idx: int) -> FrameRef:
    return FrameRef(video_id=video, frame_idx=idx)


def test_soft_intersect_cong_diem_qua_cac_query():
    # Cùng một frame trúng cả 2 query -> điểm phải là tổng.
    per_query = [[(f("V1", 10), 0.4)], [(f("V1", 10), 0.3)]]
    out = soft_intersect(per_query, min_match=2)
    assert len(out) == 1
    assert out[0].score == 0.7
    assert out[0].matched_queries == [0, 1]


def test_soft_intersect_loai_frame_khop_it_hon_nguong():
    per_query = [[(f("V1", 10), 0.4)], [(f("V2", 20), 0.9)]]
    # Không frame nào trúng cả 2 query -> min_match=2 phải ra rỗng, kể cả khi có
    # frame điểm rất cao. Đây là điểm khác biệt với việc chỉ sort theo điểm.
    assert soft_intersect(per_query, min_match=2) == []
    assert len(soft_intersect(per_query, min_match=1)) == 2


def test_soft_intersect_sap_xep_giam_dan():
    per_query = [[(f("V1", 1), 0.2), (f("V1", 2), 0.9), (f("V1", 3), 0.5)]]
    out = soft_intersect(per_query, min_match=1)
    assert [c.score for c in out] == [0.9, 0.5, 0.2]


def test_frame_khac_video_khong_bi_gop_nham():
    # Hai video khác nhau cùng frame_idx 10 phải là hai ứng viên riêng biệt.
    per_query = [[(f("V1", 10), 0.4), (f("V2", 10), 0.4)]]
    assert len(soft_intersect(per_query, min_match=1)) == 2


def test_frame_trung_trong_mot_query_chi_tinh_mot_lan():
    """Hồi quy: Milvus đang nạp dở có thể trả cùng một frame hai lần.

    Nếu cộng dồn, frame trùng tự nhân đôi điểm và chiếm mất top đầu — đúng chỗ
    quyết định R@1. Và matched_queries sẽ đếm sai số vế đã khớp.
    """
    per_query = [[(f("V1", 10), 0.4), (f("V1", 10), 0.4)], [(f("V1", 10), 0.3)]]
    out = soft_intersect(per_query, min_match=2)
    assert len(out) == 1
    assert out[0].matched_queries == [0, 1]
    assert abs(out[0].score - 0.7) < 1e-9


def test_ban_trung_lech_diem_thi_giu_ban_cao_nhat():
    per_query = [[(f("V1", 10), 0.4), (f("V1", 10), 0.45)]]
    out = soft_intersect(per_query, min_match=1)
    assert abs(out[0].score - 0.45) < 1e-9


def test_trung_lap_khong_lam_qua_min_match():
    # Trúng 1 query nhưng trả 3 bản trùng vẫn chỉ là 1 vế đã khớp.
    per_query = [[(f("V1", 10), 0.4)] * 3, []]
    assert soft_intersect(per_query, min_match=2) == []


class _CaptionStubs:
    name, collection = "siglip2", "siglip2_frames"

    def encode_text(self, texts):
        return [[0.0]] * len(texts)

    def search(self, collection, vector, top_k, video_ids=None):
        return [(f(collection, 1), 0.5)]

    def search_caption(self, text, top_k, video_ids=None):
        return ["BM25:1"]


def _caption_branches(monkeypatch, weight):
    from config import settings
    from core import retrieval
    from core.schemas import Filters

    monkeypatch.setattr(settings, "RRF_W_CAPTION", weight)
    monkeypatch.setattr(retrieval, "get_encoder", lambda name: type("E", (_CaptionStubs,), {"collection": "caption_" + name})())
    s = _CaptionStubs()
    return retrieval.prepare_search(s, s, s, ["a", "b"], Filters(), 10)[0]


def test_nhanh_caption_chay_du_ba_nhanh_khi_bat(monkeypatch):
    branches = _caption_branches(monkeypatch, 9.0)
    assert sorted(branches) == ["cap_bge", "cap_bm25", "cap_viemb", "milvus"]
    assert branches["cap_bm25"]() == ["BM25:1"]
    assert branches["cap_bge"]() == ["caption_bge:1"]
    assert branches["cap_viemb"]() == ["caption_viemb:1"]


def test_weight_caption_bang_0_thi_tat_ca_ba_nhanh(monkeypatch):
    assert sorted(_caption_branches(monkeypatch, 0.0)) == ["milvus"]
