"""Unit test cho tìm-bằng-ảnh (kéo-thả một frame vào giai đoạn để tìm cảnh
tương tự). Không chạm DB/model thật: `video.get_jpeg` và `Image.open` được
monkeypatch thành stub, giống cách `test_search.py` stub Milvus/Encoder.
"""
import core.retrieval as retrieval
from core.schemas import FrameRef, SearchRequest, Stage
from core.search import solve

from test_search import _Ctx, _Milvus, f, idxs


class _FakeImg:
    """Đứng thay PIL.Image — chỉ cần `.convert()` trả về chính nó để khớp
    `Image.open(...).convert("RGB")` trong core/retrieval.py."""

    def __init__(self, key):
        self.key = key

    def convert(self, mode):
        return self


def _stub_video_and_pil(monkeypatch, broken=()):
    """`get_jpeg` trả bytes = "video:frame" (đóng vai JPEG giả), `Image.open`
    đọc lại đúng chuỗi đó thành `_FakeImg` — vòng round-trip giả nhưng giữ
    được danh tính (video_id, frame_idx) xuyên suốt để encode_image tra lại
    đúng key. `broken`: tập (video_id, frame_idx) coi như đọc ảnh hỏng."""

    def fake_get_jpeg(video_id, frame_idx):
        if (video_id, frame_idx) in broken:
            return None
        return ("%s:%d" % (video_id, frame_idx)).encode()

    def fake_open(buf):
        return _FakeImg(buf.getvalue().decode())

    monkeypatch.setattr(retrieval.video, "get_jpeg", fake_get_jpeg)
    monkeypatch.setattr(retrieval.Image, "open", fake_open)


class _EncoderWithImage:
    """`_Encoder` gốc (test_search.py) không có encode_image — thêm ở đây để
    không đụng file test khác. "Vector" ảnh CHÍNH LÀ key `_FakeImg`, cùng nếp
    "vector đứng tên chính nội dung" mà `_Encoder.encode_text` đã dùng."""

    collection = "siglip_frames"

    def encode_text(self, texts):
        return list(texts)

    def encode_image(self, images):
        return [img.key for img in images]


class _CtxImg(_Ctx):
    def encoder(self):
        return _EncoderWithImage()


def img(video: str, idx: int) -> FrameRef:
    return FrameRef(video_id=video, frame_idx=idx)


def test_anh_mau_tao_hit_moi(monkeypatch):
    """Ảnh mẫu (không kèm câu chữ nào) vẫn retrieve được — nhánh milvus chạy
    khi có ẢNH dù không có chữ."""
    _stub_video_and_pil(monkeypatch)
    ctx = _CtxImg(_Milvus({"V1:10": [(f("V1", 20), 0.9)]}))
    req = SearchRequest(stages=[Stage(image_refs=[img("V1", 10)])])

    res = solve(req, ctx)

    assert idxs(res) == [20]


def test_min_match_dem_ca_anh_lan_chu(monkeypatch):
    """1 câu chữ + 1 ảnh, min_match=2 ép CẢ HAI vế phải khớp — frame chỉ khớp
    một vế phải chết, đúng cách `effective_min_match` giờ đếm ảnh vào số vế."""
    _stub_video_and_pil(monkeypatch)
    ctx = _CtxImg(_Milvus({
        "nguoi ao do": [(f("V1", 10), 0.9), (f("V1", 30), 0.4)],  # V1:30 chỉ khớp câu chữ
        "V1:10": [(f("V1", 10), 0.8)],                             # V1:10 khớp cả hai vế
    }))
    req = SearchRequest(stages=[Stage(
        queries=["nguoi ao do"], image_refs=[img("V1", 10)], min_match=2,
    )])

    res = solve(req, ctx)

    assert idxs(res) == [10], "chi frame khop CA hai ve (chu + anh) song"


def test_matched_queries_khong_bao_gom_anh_khong_ismerror(monkeypatch):
    """`matched_queries` (dùng để UI tô sáng câu chữ đã khớp) chỉ chứa chỉ số
    câu chữ thật — ảnh không có ô nào để tô nên không được lẫn vào, và việc
    lọc `q < len(text_idx)` không được ném IndexError khi ảnh đứng cuối danh
    sách hit đã nối (text trước, ảnh sau)."""
    _stub_video_and_pil(monkeypatch)
    ctx = _CtxImg(_Milvus({
        "nguoi ao do": [(f("V1", 10), 0.9)],
        "V1:10": [(f("V1", 10), 0.8)],
    }))
    req = SearchRequest(stages=[Stage(
        queries=["nguoi ao do"], image_refs=[img("V1", 10)], min_match=1,
    )])

    res = solve(req, ctx)  # không ném lỗi là đủ để khoá hồi quy IndexError

    assert res.chains[0].frames[0].frame_idx == 10


def test_anh_hong_nem_value_error(monkeypatch):
    """Đọc ảnh hỏng (frame_idx sai, `video.get_jpeg` trả None) phải là lỗi CỦA
    CLIENT (ValueError -> 400), không được lẫn vào `RetrievalUnavailable` (503)
    mà `fused_search` bọc quanh lỗi trong các nhánh — xem cảnh báo ở
    core/retrieval.py::search về việc đọc ảnh EAGER trước khi vào branches."""
    _stub_video_and_pil(monkeypatch, broken={("V1", 999)})
    ctx = _CtxImg(_Milvus({}))
    req = SearchRequest(stages=[Stage(image_refs=[img("V1", 999)])])

    try:
        solve(req, ctx)
        assert False, "phai nem ValueError khi anh hong"
    except ValueError:
        pass
