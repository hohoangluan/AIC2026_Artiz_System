"""Hợp đồng dữ liệu giữa core và routers.

Router chỉ nhận/trả các kiểu ở file này. Cần thêm trường cho một trường hợp
riêng thì dùng Candidate.extra thay vì mở rộng hợp đồng.
"""
import math
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from config import settings


class FrameRef(BaseModel):
    """Trỏ tới đúng một khung hình.

    Vì sao tách frame_idx và keyframe_id: đề thi chấm theo chỉ số frame GỐC
    trong file mp4 (§9.1 — nộp nhầm chỉ số keyframe là mất trắng điểm). Trong
    khi keyframe_id chỉ là khoá nội bộ của Milvus/Mongo/ES. Đặt tên tách bạch để
    không thể nhầm; không có trường nào tên "frame_id" trơn.
    """

    video_id: str
    frame_idx: int                  # frame gốc trong mp4 — thứ DUY NHẤT được nộp
    keyframe_id: str = ""           # khoá nội bộ, ví dụ "L21_V013_270"
    shot_id: str = ""               # rỗng với dữ liệu batch1 (chưa chạy shot detect)
    timestamp_ms: int = 0


class Candidate(BaseModel):
    """Một ứng viên trả về từ retrieval, kèm điểm và bằng chứng."""

    frame: FrameRef
    score: float
    matched_queries: List[int] = Field(default_factory=list)  # chỉ số các query đã khớp
    image_url: str = ""
    extra: Dict[str, object] = Field(default_factory=dict)    # chỗ cho từng task tự mở rộng


class Chain(BaseModel):
    """Một chuỗi frame theo thời gian — mỗi giai đoạn đúng một frame."""

    video_id: str
    frames: List[FrameRef]
    score: float
    image_urls: List[str] = Field(default_factory=list)  # song song với frames


class QaAnswer(BaseModel):
    """Đáp án Gemini đọc từ ảnh, cho ĐÚNG MỘT frame người dùng đã chọn."""

    frame: FrameRef
    answer: str
    confidence: float = 0.0
    # Nhiều đáp án cho cùng một frame là hợp lệ và có lợi: được nộp 100 dòng, nên
    # dòng 1 và dòng 2 có thể cùng video/frame nhưng khác answer.
    evidence_frames: List[int] = Field(default_factory=list)


class FrameInfo(BaseModel):
    """Toàn bộ thông tin đã biết về một frame, cho màn hình soi chi tiết."""

    frame: FrameRef
    image_url: str = ""
    ocr_text: str = ""
    ocr_api: str = ""
    caption: str = ""
    transcript: str = ""
    objects: Dict[str, float] = Field(default_factory=dict)


class Filters(BaseModel):
    """Bộ lọc cứng chạy trên Elasticsearch. Không góp điểm, chỉ giữ/loại."""

    ocr: Optional[str] = None
    asr: Optional[str] = None
    caption: Optional[str] = None
    # Lọc theo object: danh sách TÊN tag phải cùng xuất hiện.
    # Dữ liệu chỉ có tên tag + độ tin cậy, KHÔNG có số lượng, nên cú pháp đếm kiểu
    # "person>2" là không khả thi với schema hiện tại.
    objects: List[str] = Field(default_factory=list)
    object_min_score: float = 0.0
    video_ids: List[str] = Field(default_factory=list)  # giới hạn trong vài video

    def is_empty(self) -> bool:
        return not (self.ocr or self.asr or self.caption or self.objects or self.video_ids)

# ── Hợp đồng của /search ─────────────────────────────────────────────────


class Stage(BaseModel):
    """Một giai đoạn = một cảnh, mô tả bằng NHIỀU câu bình đẳng.

    `queries[0]` là ô Query trên UI và phần còn lại là gợi ý, nhưng thứ tự KHÔNG
    mang ý nghĩa gì với backend — mọi câu chấm điểm như nhau (điểm = tổng cosine
    các câu đã khớp, xem retrieval.soft_intersect). Vì thế không có trường nào
    tên `hints`: đặt tên riêng cho phần đuôi sẽ ám chỉ một trọng số khác.

    Filter thuộc về GIAI ĐOẠN, không phải từng câu: trong một cảnh, giới hạn
    OCR/ASR/object/video khác nhau cho từng vế mô tả là vô nghĩa.
    """

    queries: List[str] = Field(default_factory=list)
    filters: Filters = Field(default_factory=Filters)
    # None = tự tính ceil(M/2): đòi khớp quá nửa số vế thì cân được recall và
    # nhiễu; ép min_match = M thường ra rỗng khi cảnh được tả nhiều vế.
    min_match: Optional[int] = Field(None, ge=1)

    def effective_min_match(self) -> int:
        # Đếm theo câu CÓ CHỮ, không phải len(queries): UI gửi cả ô gợi ý còn
        # trống, để nguyên thì 1 câu thật + 2 ô trống thành min_match=2 và nhánh
        # milvus luôn rỗng.
        used = [q for q in self.queries if q.strip()]
        if not used:
            return 1
        if self.min_match is not None:
            return min(self.min_match, len(used))
        return max(1, math.ceil(len(used) * settings.DEFAULT_MIN_MATCH_RATIO))


class SearchRequest(BaseModel):
    """Một danh sách giai đoạn — đường tìm kiếm DUY NHẤT.

    Không còn `mode`: một giai đoạn nhiều câu CHÍNH LÀ mode simi cũ, chỉ khác vỏ
    bọc Chain 1 frame (xem core/align.py::align_video). Bài toán đem nộp
    (KIS/Q&A/TRAKE) không xuất hiện ở đây vì nó chỉ quyết định định dạng nộp, và
    giỏ đáp án đã giữ sẵn nó.
    """

    stages: List[Stage] = Field(..., min_length=1)
    top_k: int = Field(settings.TOP_K, ge=1, le=settings.MILVUS_MAX_TOP_K)
    limit: int = Field(settings.MAX_ANSWERS, ge=1, le=settings.MAX_ANSWERS)
    min_gap: int = Field(settings.TRAKE_MIN_GAP, ge=0)
    max_gap: int = Field(settings.TRAKE_MAX_GAP, ge=1)


class SearchResponse(BaseModel):
    """Chain là đơn vị NGUYÊN KHỐI (một video + N frame).

    Làm phẳng nó thành Candidate thì tầng trên phải tự đoán frame nào thuộc
    chuỗi nào — kể cả khi chỉ có một giai đoạn và mỗi chuỗi đúng một frame.
    """

    chains: List[Chain] = Field(default_factory=list)
    total: int

