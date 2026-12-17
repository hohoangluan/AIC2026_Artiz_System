"""Test tầng LLM chạy thật.

Chia hai nhóm:
  - degrade: chạy được KHÔNG cần API key. Kiểm hệ thống vẫn hoạt động y như cũ
    khi Gemini vắng mặt. Đây là nhóm quan trọng nhất — Gemini là dịch vụ ngoài
    duy nhất, nó không được phép kéo sập tìm kiếm.
  - gemini: cần GEMINI_API_KEY, tự bỏ qua nếu thiếu.

Từ khi search gộp còn hai mode, rewrite không nằm trong đường tìm kiếm nữa: UI
gọi rewrite riêng cho từng dòng rồi mới gửi câu đã chọn đi tìm. Nên "degrade"
bây giờ nghĩa là rewrite trả rỗng, chứ không phải solver tự lùi về query gốc.
"""
import pytest

from config import settings
from core.schemas import SearchRequest, Stage
from core.search import solve

pytestmark = pytest.mark.live

QUERY_VI = "một sân bóng cỏ xanh nhìn từ trên cao"


@pytest.fixture
def has_key():
    if not settings.GEMINI_API_KEY:
        pytest.skip("Chua dat GEMINI_API_KEY")


# ── Không cần API key ─────────────────────────────────────────────────────

def test_search_khong_dung_gemini(live):
    """Đường tìm kiếm phải chạy được với một client Gemini hỏng hoàn toàn.

    Đây là kiểm chứng cấu trúc: nếu ai đó nối lại Gemini vào solver thì test này
    đỏ ngay, thay vì để một lượt tìm kiếm phụ thuộc dịch vụ ngoài mà không ai biết.
    """
    from core.llm.gemini import GeminiClient

    saved = live.gemini
    live.gemini = GeminiClient(api_key="khoa-sai-hoan-toan", timeout=10)
    try:
        res = solve(
            SearchRequest(stages=[Stage(queries=["a green sports field"])], top_k=200, limit=5),
            live,
        )
        assert res.chains, "Gemini hong lam hong ca luot tim kiem"
    finally:
        live.gemini = saved


def test_llm_cache_ghi_va_doc_duoc(live):
    key = live.llm_cache.key("m", "test", "payload")
    live.llm_cache.put(key, ["a", "b"])
    assert live.llm_cache.get(key) == ["a", "b"]
    live.llm_cache.col.delete_one({"_id": key})


# ── Rewrite = model dịch tại chỗ (cần GPU); VQA bên dưới cần API key ──────

def test_rewrite_that_tra_tieng_anh(live):
    from core.llm.rewrite import rewrite_queries

    out = rewrite_queries(QUERY_VI)
    assert out and len(out) == 1
    for q in out:
        assert q.strip()
        # Không còn dấu tiếng Việt nghĩa là đã dịch sang tiếng Anh.
        assert not any(ch in q for ch in "ăâđêôơưàáảãạ"), q


def test_rewrite_cai_thien_thu_hang_cua_frame_dung(live):
    """Phép đo có ý nghĩa duy nhất: rewrite có kéo frame đúng lên cao hơn không.

    Không ghim cứng một frame_idx: corpus đang được nạp thêm, frame nào đứng đầu
    sẽ đổi theo. Thay vào đó tự lấy mốc mỗi lần chạy — kết quả số 1 của bản tiếng
    Anh viết tay được coi là frame đúng, rồi đo thứ hạng của chính nó dưới truy
    vấn tiếng Việt có và không có rewrite.
    """
    from core.llm.rewrite import rewrite_queries

    def top_candidates(queries, limit=100):
        return solve(
            SearchRequest(
                stages=[Stage(queries=queries)], top_k=2000, limit=limit
            ),
            live,
        ).chains

    anchor = top_candidates(["aerial view of a green grass football pitch"], limit=1)
    assert anchor, "Khong lay duoc moc de do"
    target = (anchor[0].video_id, anchor[0].frames[0].frame_idx)

    rewritten = rewrite_queries(QUERY_VI)
    assert rewritten, "Rewrite that bai, khong do duoc"

    def rank_of(queries):
        for i, c in enumerate(top_candidates(queries)):
            if (c.video_id, c.frames[0].frame_idx) == target:
                return i + 1
        return None

    # Giữ query gốc CẠNH bản rewrite: nếu model dịch chệch ý thì bản gốc vẫn kéo
    # được frame đúng về. Đây đúng là thứ UI gửi lên khi người dùng chọn một biến thể.
    before, after = rank_of([QUERY_VI]), rank_of(rewritten + [QUERY_VI])
    print("\n[do luong] moc=%s | thu hang: khong rewrite=%s, co rewrite=%s"
          % (target, before, after))

    assert after is not None, "Sau rewrite van khong thay frame moc trong top 100"
    if before is not None:
        assert after <= before, "Rewrite lam thu hang te di: %d -> %d" % (before, after)


def test_vqa_tra_dung_hop_dong(live, has_key):
    """Kiểm HỢP ĐỒNG của VQA — phần phải đúng 100% mọi lần chạy.

    Tách khỏi phần kiểm chất lượng bên dưới có chủ đích: nội dung câu trả lời do
    model quyết định và thay đổi giữa các lần gọi, còn hình dạng dữ liệu trả về
    thì phải cố định. Trộn hai thứ vào một test khiến lỗi code bị lẫn với lỗi
    model, và test đỏ ngẫu nhiên thì không ai còn tin nó nữa.
    """
    from core.schemas import FrameRef
    from core.vqa import answer_one

    model = live.llm_model("vlm")
    frame = FrameRef(video_id="L21_V013", frame_idx=33110)
    ans = answer_one(
        live, live.gemini, model, frame,
        "What colour is the sports field?", lang="English", n_frames=1,
    )
    assert ans is not None
    assert ans.answer.strip(), "answer rong van bi tra ve — phai tra None moi dung"
    assert 0.0 <= ans.confidence <= 1.0
    # frame phải được giữ nguyên: đáp án gắn sai frame thì đề chấm 0 dù answer đúng.
    assert ans.frame.video_id == "L21_V013" and ans.frame.frame_idx == 33110


def test_vqa_doc_duoc_noi_dung_anh(live, has_key):
    """Kiểm CHẤT LƯỢNG: model có thực sự nhìn ảnh không, hay đang bịa.

    Frame này đã xác nhận bằng mắt: sân cỏ xanh nhìn từ trực thăng, xung quanh là
    nhà và đường màu nâu xám. Nên chấp nhận cả nhóm màu có thật trong khung hình —
    ép đúng một từ là tung đồng xu (đã gặp: 5 lần chạy có 1 lần trả "brown").
    Điều thực sự cần bắt là model trả một màu KHÔNG có trong ảnh, nghĩa là nó
    đang đoán từ câu hỏi chứ không đọc ảnh.
    """
    from core.schemas import FrameRef
    from core.vqa import answer_one

    model = live.llm_model("vlm")
    frame = FrameRef(video_id="L21_V013", frame_idx=33110)
    ans = answer_one(
        live, live.gemini, model, frame,
        "What colour is the sports field?", lang="English", n_frames=1,
    )
    assert ans is not None
    print("\n[vqa] answer=%r confidence=%.2f" % (ans.answer, ans.confidence))

    plausible = ("green", "brown", "grey", "gray", "tan", "beige")
    assert any(c in ans.answer.lower() for c in plausible), (
        "Model tra mau khong co trong anh (%r) — dau hieu no doan tu cau hoi "
        "chu khong doc anh" % ans.answer
    )
