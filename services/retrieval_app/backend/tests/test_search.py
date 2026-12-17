"""Unit test cho /search. Không chạm DB, không nạp model.

Encoder/Milvus/Elastic được thay bằng stub: thứ cần khoá ở đây là hình dạng kết
quả và các luật giao/lọc, không phải chất lượng retrieval (đã có test live lo).
"""
import threading

import pytest

from core.schemas import Filters, FrameRef, SearchRequest, Stage
from core.search import solve


class _Encoder:
    collection = "siglip_frames"

    def encode_text(self, texts):
        # "Vector" của stub CHÍNH LÀ câu đó. Các giai đoạn (và các câu trong một
        # giai đoạn) chạy song song nên không thể khớp kết quả theo thứ tự lời
        # gọi nữa — phải khớp theo nội dung mới xác định được.
        return list(texts)


class _Milvus:
    """Hit cố định cho từng CÂU, tra theo nội dung câu.

    `scopes` ghi video_ids của từng câu — dùng để khoá luật "filter của giai
    đoạn áp cho MỌI câu trong giai đoạn đó". Đếm/ghi dưới lock vì nhiều thread
    gọi cùng lúc.
    """

    def __init__(self, per_query):
        self.per_query = per_query
        self.calls = 0
        self.scopes = {}
        self._lock = threading.Lock()

    def search(self, collection, query, top_k, video_ids=None):
        with self._lock:
            self.calls += 1
            self.scopes[query] = video_ids
        return self.per_query.get(query, [])


class _Elastic:
    """Ba danh sách là ba nhánh xếp hạng của late fusion."""

    def __init__(self, ocr=None, asr=None, objects=None):
        self.ocr = ocr or []
        self.asr = asr or []
        self.objects = objects or []

    def search_ocr(self, text, top_k, video_ids=None):
        return self.ocr

    def search_asr(self, text, top_k, video_ids=None):
        return self.asr

    def search_objects(self, labels, top_k, video_ids=None):
        return self.objects


class _Mongo:
    """`frames` là danh sách FrameRef sẵn có — list_frames_by_video lọc theo
    video_id, giả lập collection frames của Mongo."""

    def __init__(self, frames=None):
        self.frames = frames or []

    def list_frames_by_video(self, video_ids):
        return [fr for fr in self.frames if fr.video_id in video_ids]


class _Ctx:
    def __init__(self, milvus, elastic=None, mongo=None):
        self.milvus = milvus
        self.elastic = elastic or _Elastic()
        self.mongo = mongo or _Mongo()
        self.read_api = None  # unit test không chạm Read API thật

    def encoder(self):
        return _Encoder()


def f(video: str, idx: int) -> FrameRef:
    return FrameRef(video_id=video, frame_idx=idx)


def one(*queries, **kw) -> SearchRequest:
    """Một giai đoạn, cho gọn ở các test không quan tâm tới chuỗi."""
    return SearchRequest(stages=[Stage(queries=list(queries), **kw)])


def idxs(res) -> list:
    """frame_idx của các chuỗi 1-frame, theo đúng thứ hạng."""
    return [c.frames[0].frame_idx for c in res.chains]


# ── Gợi ý trong một giai đoạn: soft_intersect ────────────────────────────

def test_goi_y_giao_mem_trong_mot_giai_doan():
    """3 câu tả cùng một cảnh, min_match mặc định = 2: khớp 2/3 sống, 1/3 chết.

    Đây là toàn bộ lý do có gợi ý — một câu dài nhiều mệnh đề cho vector trung
    bình hoá, ba câu ngắn giao lại giữ được từng vế.
    """
    ctx = _Ctx(_Milvus({
        "nguoi ao do": [(f("V1", 10), 0.9), (f("V1", 20), 0.5)],
        "dang cam o": [(f("V1", 10), 0.8)],          # -> V1:10 khớp 2/3
        "truoc cong truong": [(f("V1", 30), 0.7)],   # -> V1:30 khớp 1/3
    }))
    res = solve(one("nguoi ao do", "dang cam o", "truoc cong truong"), ctx)

    assert idxs(res) == [10], "chi frame khop >= 2/3 duoc giu"
    assert ctx.milvus.calls == 3, "moi cau phai retrieve doc lap"


def test_diem_la_tong_cosine_cac_cau_da_khop():
    """Frame khớp nhiều vế phải xếp trên frame khớp ít vế, kể cả khi từng vế
    của nó điểm thấp hơn."""
    from core.retrieval import soft_intersect

    out = soft_intersect(
        [
            [(f("V1", 10), 0.30), (f("V1", 20), 0.55)],
            [(f("V1", 10), 0.30)],
        ],
        min_match=1,
    )
    assert [c.frame.frame_idx for c in out] == [10, 20]  # 0.60 > 0.55


def test_min_match_mac_dinh_la_ceil_m_chia_2():
    assert Stage(queries=["a"]).effective_min_match() == 1
    assert Stage(queries=["a", "b"]).effective_min_match() == 1
    assert Stage(queries=["a", "b", "c"]).effective_min_match() == 2
    assert Stage(queries=["a", "b", "c", "d"]).effective_min_match() == 2
    assert Stage(queries=["a", "b", "c", "d", "e"]).effective_min_match() == 3


def test_min_match_dem_theo_cau_co_chu():
    """UI gửi cả ô gợi ý còn trống. Đếm cả ô trống thì 1 câu thật + 2 ô trống ra
    min_match=2 và nhánh milvus luôn rỗng."""
    assert Stage(queries=["a", "", "   "]).effective_min_match() == 1
    assert Stage(queries=["", ""]).effective_min_match() == 1


def test_min_match_gui_tay_bi_kep_theo_so_cau():
    assert Stage(queries=["a", "b"], min_match=9).effective_min_match() == 2


def test_o_goi_y_trong_khong_sinh_loi_goi_milvus():
    ctx = _Ctx(_Milvus({"nguoi ao do": [(f("V1", 10), 0.9)]}))
    res = solve(one("nguoi ao do", "", "  "), ctx)

    assert ctx.milvus.calls == 1
    assert idxs(res) == [10]


def test_filter_cua_giai_doan_ap_cho_moi_cau():
    """Filter thuộc về giai đoạn, không phải từng câu — cả 3 lời gọi Milvus đều
    phải mang cùng một phạm vi video."""
    ctx = _Ctx(_Milvus({
        "a": [(f("V1", 10), 0.9)],
        "b": [(f("V1", 10), 0.8)],
        "c": [(f("V1", 10), 0.7)],
    }))
    solve(one("a", "b", "c", filters=Filters(video_ids=["V1"])), ctx)

    assert ctx.milvus.scopes == {"a": ["V1"], "b": ["V1"], "c": ["V1"]}


# ── Hình dạng kết quả ────────────────────────────────────────────────────

def test_mot_giai_doan_tra_chuoi_mot_frame():
    """Không còn mode=simi: một giai đoạn cho ra chuỗi 1 frame, đúng thứ tự RRF."""
    ctx = _Ctx(_Milvus({"x": [(f("V1", 10), 0.9), (f("V1", 20), 0.5)]}))
    res = solve(one("x"), ctx)

    assert idxs(res) == [10, 20]
    assert all(len(c.frames) == 1 for c in res.chains)
    assert res.total == 2


def test_cat_ve_limit_nhung_total_van_la_so_that():
    """total là số chuỗi tìm được, không phải số dòng trả về — UI cần nó để biết
    còn bao nhiêu phía sau."""
    hits = [(f("V1", i), 1.0 - i / 100.0) for i in range(10)]
    ctx = _Ctx(_Milvus({"x": hits}))
    res = solve(SearchRequest(stages=[Stage(queries=["x"])], limit=3), ctx)

    assert len(res.chains) == 3
    assert res.total == 10


def test_mot_giai_doan_chi_dung_chain_cho_ket_qua_thuc_su_tra_ve(monkeypatch):
    """5000 ứng viên nhưng chỉ trả 100 thì chỉ được dựng 100 Chain.

    Chain là model pydantic, mỗi cái một lượt validate, nên dựng đủ 5000 rồi cắt
    còn 100 khiến chi phí tỉ lệ với `top_k` thay vì với số kết quả người dùng
    thấy. Đo 2026-08-13 trên kho thật (top_k=5000, 1 giai đoạn 1 câu): riêng
    align+sort tốn 0,171s trong 0,449s CPU của cả lượt /search — khoản lớn nhất.
    """
    from core.schemas import Chain

    dung = []
    goc = Chain.__init__

    def dem(self, **kw):
        dung.append(1)
        goc(self, **kw)

    monkeypatch.setattr(Chain, "__init__", dem)

    hits = [(f("V1", i * 10), 1.0 - i / 5000.0) for i in range(5000)]
    ctx = _Ctx(_Milvus({"x": hits}))
    res = solve(SearchRequest(stages=[Stage(queries=["x"])], limit=100), ctx)

    assert res.total == 5000
    assert idxs(res) == [i * 10 for i in range(100)], "thu hang phai y het truoc"
    assert len(dung) == 100, "dung %d Chain cho 100 ket qua" % len(dung)


def test_gan_image_url_cho_moi_frame_cua_chuoi():
    ctx = _Ctx(_Milvus({"a": [(f("V1", 100), 0.9)], "b": [(f("V1", 500), 0.8)]}))
    res = solve(
        SearchRequest(stages=[Stage(queries=["a"]), Stage(queries=["b"])], min_gap=1),
        ctx,
    )
    chain = res.chains[0]
    assert len(chain.image_urls) == len(chain.frames)
    assert all(chain.image_urls)


# ── Nhánh OCR/ASR/object/video của một giai đoạn ─────────────────────────

def test_ocr_them_duoc_frame_moi_chu_khong_chi_bot():
    """Toàn bộ lý do dùng late fusion: OCR là một nhánh xếp hạng riêng, không
    phải bộ lọc chạy sau vector."""
    from core.retrieval import frame_key

    ctx = _Ctx(
        _Milvus({"a": [(f("V1", 100), 0.9)]}),
        _Elastic(ocr=[frame_key("V1", 200)]),
    )
    res = solve(one("a", filters=Filters(ocr="bien so")), ctx)

    assert idxs(res) == [100, 200]


def test_ocr_day_duoc_frame_khop_vector_yeu_len_tren():
    from core.retrieval import frame_key

    ctx = _Ctx(
        _Milvus({"a": [(f("V1", 100), 0.9), (f("V1", 200), 0.5)]}),
        _Elastic(ocr=[frame_key("V1", 200)]),
    )
    res = solve(one("a", filters=Filters(ocr="bien so")), ctx)

    assert idxs(res) == [200, 100]


def test_giai_doan_chi_co_video_ids_la_pham_vi_chu_khong_phai_tin_hieu():
    """video_ids thu hẹp các nhánh khác; đứng cạnh một giai đoạn có chữ thì tự
    nó không sinh ứng viên nào."""
    ctx = _Ctx(_Milvus({"a": [(f("V1", 100), 0.9)]}), _Elastic())
    res = solve(
        SearchRequest(
            stages=[
                Stage(queries=["a"]),
                Stage(queries=[""], filters=Filters(video_ids=["V1"])),
            ],
            min_gap=1,
        ),
        ctx,
    )

    assert res.chains == [], "giai doan 2 khong co ung vien -> khong chuoi nao"
    assert ctx.milvus.calls == 1


def test_objects_di_cung_tin_hieu_khac_thi_la_loc_cung_sau_fusion():
    from core.retrieval import frame_key

    ctx = _Ctx(
        _Milvus({"a": [(f("V1", 100), 0.9), (f("V1", 200), 0.8)]}),
        _Elastic(objects=[frame_key("V1", 200)]),
    )
    res = solve(one("a", filters=Filters(objects=["Person"])), ctx)

    assert idxs(res) == [200]


def test_objects_dung_mot_minh_thi_thanh_nhanh_tim_kiem():
    """Không còn tín hiệu nào khác để nó thu hẹp, nên nó phải tự retrieve."""
    from core.retrieval import frame_key

    ctx = _Ctx(_Milvus({}), _Elastic(objects=[frame_key("V9", 7)]))
    res = solve(one("", filters=Filters(objects=["Person"])), ctx)

    assert [(c.video_id, c.frames[0].frame_idx) for c in res.chains] == [("V9", 7)]
    assert ctx.milvus.calls == 0


def test_video_ids_dung_mot_minh_thi_thanh_nhanh_tim_kiem():
    ctx = _Ctx(_Milvus({}), mongo=_Mongo([f("V1", 10), f("V1", 20)]))
    res = solve(one("", filters=Filters(video_ids=["V1"])), ctx)

    assert idxs(res) == [10, 20]
    assert ctx.milvus.calls == 0


def test_giai_doan_trong_hoan_toan_khong_ra_ung_vien_nao():
    ctx = _Ctx(_Milvus({}), _Elastic())
    res = solve(one(""), ctx)
    assert res.chains == []
    assert res.total == 0


# ── Nhiều giai đoạn: căn thời gian ───────────────────────────────────────

def test_chuoi_nguyen_khoi_khong_lam_phang():
    ctx = _Ctx(_Milvus({"a": [(f("V1", 100), 0.9)], "b": [(f("V1", 500), 0.8)]}))
    res = solve(
        SearchRequest(stages=[Stage(queries=["a"]), Stage(queries=["b"])], min_gap=1),
        ctx,
    )

    assert len(res.chains) == 1
    assert [x.frame_idx for x in res.chains[0].frames] == [100, 500]


def test_loai_video_thieu_giai_doan():
    """Sai video là toàn bộ truy vấn bằng 0, nên video thiếu dù một giai đoạn
    phải bị loại chứ không được chắp vá."""
    ctx = _Ctx(_Milvus({
        "a": [(f("V1", 100), 0.9), (f("V2", 100), 0.9)],
        "b": [(f("V1", 500), 0.8)],                   # V2 không có giai đoạn 2
    }))
    res = solve(
        SearchRequest(stages=[Stage(queries=["a"]), Stage(queries=["b"])], min_gap=1),
        ctx,
    )

    assert [c.video_id for c in res.chains] == ["V1"]


def test_diem_chuoi_dung_cong_thuc_chain_score():
    """Điểm chuỗi = tổng điểm RRF từng giai đoạn, chiết khấu theo khoảng cách
    (core/align.py::chain_score)."""
    from config import settings

    ctx = _Ctx(_Milvus({"a": [(f("V1", 100), 0.9)], "b": [(f("V1", 500), 0.8)]}))
    res = solve(
        SearchRequest(stages=[Stage(queries=["a"]), Stage(queries=["b"])], min_gap=1),
        ctx,
    )

    rrf = settings.RRF_W_MILVUS / (settings.RRF_K + 1)  # một hit duy nhất -> hạng 1 ở mỗi giai đoạn
    decay = 0.5 ** (400 / settings.CHAIN_DECAY_HALF_LIFE)
    assert abs(res.chains[0].score - (rrf + rrf) * decay) < 1e-9


def test_ocr_them_duoc_frame_cho_dung_mot_giai_doan():
    """OCR của MỘT giai đoạn thêm ứng viên cho ĐÚNG giai đoạn đó, kể cả khi
    milvus giai đoạn đó không khớp gì."""
    from core.retrieval import frame_key

    ctx = _Ctx(
        _Milvus({"b": [(f("V1", 500), 0.8)]}),   # giai đoạn 1 không khớp gì
        _Elastic(ocr=[frame_key("V1", 200)]),
    )
    res = solve(
        SearchRequest(
            stages=[
                Stage(queries=["a"], filters=Filters(ocr="chu tren man hinh")),
                Stage(queries=["b"]),
            ],
            min_gap=1,
        ),
        ctx,
    )
    assert [x.frame_idx for x in res.chains[0].frames] == [200, 500]


def test_moi_giai_doan_giu_goi_y_rieng_cua_no():
    """Gợi ý của giai đoạn 1 không được rò sang giai đoạn 2 — mỗi giai đoạn là
    một lời gọi search() riêng."""
    ctx = _Ctx(_Milvus({
        "a": [(f("V1", 100), 0.9)],    # GĐ1 câu chính
        "a2": [(f("V1", 100), 0.8)],   # GĐ1 gợi ý
        "b": [(f("V1", 500), 0.7)],    # GĐ2 chỉ có câu chính
    }))
    res = solve(
        SearchRequest(
            stages=[Stage(queries=["a", "a2"]), Stage(queries=["b"])],
            min_gap=1,
        ),
        ctx,
    )

    assert ctx.milvus.calls == 3
    assert [x.frame_idx for x in res.chains[0].frames] == [100, 500]


# ── Ô loại trừ ───────────────────────────────────────────────────────────

def test_loai_tru_an_frame_gan_giong_o_moi_giai_doan():
    """Frame gần như y hệt frame loại trừ biến mất khỏi kết quả của MỌI giai
    đoạn; response báo số frame bị ẩn và vài frame điểm thấp nhất."""
    class _MilvusNear(_Milvus):
        def near_duplicates(self, collection, refs, radius):
            return [[(f("V1", 10), 1.0), (f("V2", 5), 0.97), (f("V3", 7), 0.951)]]

    ctx = _Ctx(_MilvusNear({
        "intro": [(f("V1", 10), 0.9), (f("V1", 40), 0.5)],
        "logo": [(f("V2", 5), 0.9), (f("V2", 50), 0.4)],
    }))
    req = SearchRequest(
        stages=[Stage(queries=["intro"]), Stage(queries=["logo"])],
        exclude_refs=[f("V1", 10)],
    )
    single = solve(SearchRequest(stages=[Stage(queries=["intro"])], exclude_refs=[f("V1", 10)]), ctx)

    assert idxs(single) == [40]
    assert solve(req, ctx).chains == [], "V1 mat giai doan 2, V2 mat giai doan 1"
    ex = single.exclusions[0]
    assert (ex.hidden, [(e.frame.frame_idx, e.score) for e in ex.edge]) == (3, [(10, 1.0), (5, 0.97), (7, 0.951)])



@pytest.mark.parametrize("stages, depth", [
    ([Stage(queries=["x", "", " "])], 2000),
    ([Stage(queries=["x"], filters=Filters(ocr="chu"))], 2000),
    ([Stage(queries=["x", "y"])], 5000),
    ([Stage(queries=["x"]), Stage(queries=["y"])], 5000),
    ([Stage(queries=["x"], filters=Filters(objects=["Person"]))], 5000),
    ([Stage(filters=Filters(ocr="chu"))], 5000),
])
def test_chi_tim_don_gian_moi_ha_do_sau(stages, depth):
    seen = []

    class Milvus(_Milvus):
        def search(self, collection, query, top_k, video_ids=None):
            seen.append(top_k)
            return []

    class Elastic(_Elastic):
        def search_ocr(self, text, top_k, video_ids=None):
            seen.append(top_k)
            return []

    solve(SearchRequest(stages=stages, auto_translate=False), _Ctx(Milvus({}), Elastic()))

    assert set(seen) == {depth}
