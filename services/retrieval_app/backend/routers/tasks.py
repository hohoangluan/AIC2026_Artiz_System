"""Route tìm kiếm và các tiện ích quanh nó.

Router chỉ làm ba việc: nhận payload, gọi core, trả kết quả. Mọi logic nằm trong
core/search.py.
"""
from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from core import search as search_core
from core import search_compare
from core.context import Context, get_context
from core.llm.rewrite import rewrite_queries
from core.schemas import (
    FrameRef,
    QaAnswer,
    SearchRequest,
    SearchResponse,
    CompareResponse,
)
from core.vqa import answer_one

# rewrite_queries giờ dùng model dịch tại chỗ, không cần Gemini.

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, ctx: Context = Depends(get_context)) -> SearchResponse:
    """Retrieve ordered stages with the requested ASR ranking method."""
    return search_core.solve(req, ctx)


@router.post("/search/compare", response_model=CompareResponse)
def compare(req: SearchRequest, ctx: Context = Depends(get_context)) -> CompareResponse:
    return search_compare.solve(req, ctx)


@router.get("/objects")
def object_classes(limit: int = 60, ctx: Context = Depends(get_context)) -> dict:
    """Các object tag phổ biến nhất, để UI cho chọn thay vì gõ tay.

    Lấy từ ES chứ không hardcode: danh sách tag đổi theo dữ liệu ingest, một
    danh sách chép cứng trong UI sẽ lệch dần mà không ai biết.
    """
    return {"classes": ctx.elastic.top_object_tags(limit)}


@router.get("/videos")
def video_ids(ctx: Context = Depends(get_context)) -> dict:
    """Toàn bộ video_id có trong DB, để UI cho chọn giới hạn tìm trong vài video
    (đẩy vào `Filters.video_ids`, xem core/retrieval.py::retrieve_per_query)."""
    return {"video_ids": ctx.mongo.list_video_ids()}


class RewriteRequest(BaseModel):
    text: str
    # n=1 (đổi 2026-08-11 từ 3). Đo trên 16 mẫu có ground truth: ba biến thể cho
    # hạng gần như y hệt nhau, và ngay cả khi CHỌN TỐT NHẤT bằng đáp án (oracle)
    # cũng không hơn biến thể đầu — R@1/R@10/R@100 = 3/9/11 ở cả hai. Không tồn
    # tại cách chọn nào trong 3 bản có ích, nên sinh thêm là phí token và phí một
    # cú bấm của người dùng.
    n: int = 1


@router.post("/rewrite")
def rewrite(req: RewriteRequest) -> dict:
    """Dịch MỘT dòng mô tả sang tiếng Anh bằng model dịch tại chỗ (envit5).

    Trước đây gọi Gemini. Giờ dùng thẳng model dịch: nhanh hơn, không phụ thuộc
    mạng, không tốn quota Gemini.

    Vẫn trả DANH SÁCH (một phần tử) chứ không trả thẳng chuỗi: UI hiện nó thành
    một chip bấm-để-điền, nên câu tiếng Việt gốc còn nguyên trong ô cho tới lúc
    người dùng đồng ý thay. Tự điền đè là mất bản gốc không lấy lại được.
    """
    out = rewrite_queries(req.text)
    return {"queries": out or []}


class AnswerRequest(BaseModel):
    video_id: str
    frame_idx: int
    question: str
    lang: str = "Vietnamese"


@router.post("/qa/answer", response_model=Optional[QaAnswer])
def qa_answer(req: AnswerRequest, ctx: Context = Depends(get_context)):
    """Gợi ý đáp án cho ĐÚNG MỘT frame người dùng đã chọn.

    Tách khỏi tìm kiếm vì một lượt VQA tốn 5–9s (decode 3 frame từ mp4 + một lượt
    Gemini kèm ảnh). Chạy tự động cho cả danh sách thì mọi lần tìm kiếm đều phải
    trả giá đó.

    Trả null khi model tự nhận không đủ thông tin — không bịa đáp án.
    """
    model = ctx.llm_model("vlm")
    if not (model and ctx.gemini.available()):
        return None
    return answer_one(
        ctx,
        ctx.gemini,
        model,
        FrameRef(video_id=req.video_id, frame_idx=req.frame_idx),
        req.question,
        lang=req.lang,
    )
