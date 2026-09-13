"""Pipeline retrieval của MỘT giai đoạn — late fusion cho mọi tín hiệu.

**Late fusion (RRF).** Mỗi tín hiệu xếp hạng ĐỘC LẬP rồi gộp bằng
`core/fusion.py`:

    nhánh milvus : q1..qN (câu chính + gợi ý) -> SigLIP -> Milvus
                   -> soft_intersect(min_match)
    nhánh ocr    : BM25 trên ocr_text/ocr_api
    nhánh asr    : BM25 trên transcript
    -> rrf_fuse hợp nhất theo frame_key -> objects lọc cứng SAU khi gộp

OCR/ASR vì thế THÊM được frame vào kết quả chứ không chỉ bớt đi — một frame có
chữ trên màn hình rất đặc trưng nhưng SigLIP khớp yếu vẫn tìm được, không cần
lọt top-k vector trước.

`search()` là hàm DUY NHẤT trả candidate đã xếp hạng, và nó phục vụ ĐÚNG MỘT
giai đoạn: `core/search.py::solve` gọi nó một lần mỗi giai đoạn rồi DP căn thời
gian (`core/align.py`). Nhiều query trong một lời gọi = nhiều câu tả CÙNG một
cảnh (câu chính + gợi ý), giao lại bằng `soft_intersect` — xem
docs/superpowers/specs/2026-08-12-stage-hints-design.md.
"""
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from concurrent.futures import ThreadPoolExecutor

import httpx

from config import settings
from core.errors import FilterUnavailable
from core.fusion import Branch, fused_search
from core.models.base import Encoder
from core.read_api import ReadApiClient, ReadApiError
from core.schemas import Candidate, Filters, FrameRef
from core.stores.elastic import ElasticStore
from core.stores.milvus import MilvusStore
from core.stores.mongo import MongoStore

# Nhánh đơn độc thì weight của chính nó không đổi được thứ tự của chính nó, nên
# "obj"/"video" không cần núm chỉnh riêng.
_WEIGHTS = {
    "milvus": settings.RRF_W_MILVUS,
    "ocr": settings.RRF_W_OCR,
    "asr": settings.RRF_W_ASR,
    "obj": 1.0,
    "video": 1.0,
}


def frame_key(video_id: str, frame_idx: int) -> str:
    """Khoá định danh một frame, dùng nhất quán ở mọi nơi cần gom/giao tập."""
    return "%s:%d" % (video_id, frame_idx)


def _frame_from_key(key: str) -> FrameRef:
    video_id, frame_idx = key.rsplit(":", 1)
    return FrameRef(video_id=video_id, frame_idx=int(frame_idx))


def retrieve_per_query(
    encoder: Encoder,
    milvus: MilvusStore,
    queries: List[str],
    top_k: int,
    video_ids: Optional[List[str]] = None,
    read_api: Optional[ReadApiClient] = None,
) -> List[List[Tuple[FrameRef, float]]]:
    """Chạy retrieval cho từng query, trả kết quả tách riêng theo query.

    Encode cả lô một lần thay vì lặp từng câu: SigLIP xử lý theo batch nhanh hơn
    nhiều so với gọi lần lượt. Tìm kiếm Milvus chạy song song nếu có nhiều query.

    `read_api`: khi một query bị giới hạn ĐÚNG MỘT video_id, đi qua AIC2026
    Read API (services/indexing, xem core/read_api.py) thay vì Milvus tại chỗ — theo yêu
    cầu người dùng (2026-08-09) để tối ưu thời gian cho đúng trường hợp này.
    0 hoặc ≥2 video vẫn qua Milvus như cũ. Không phải phụ thuộc bắt buộc: lỗi
    thì lùi về Milvus tại chỗ ngay, không làm hỏng cả lượt tìm kiếm.
    """
    if not queries:
        return []
    vectors = encoder.encode_text(queries)

    def _one(i: int) -> List[Tuple[FrameRef, float]]:
        if read_api is not None and video_ids and len(video_ids) == 1:
            try:
                return read_api.search_vector(encoder.name, vectors[i], video_ids[0], top_k)
            except (ReadApiError, httpx.RequestError):
                pass
        return milvus.search(encoder.collection, vectors[i], top_k, video_ids)

    if len(queries) == 1:
        return [_one(0)]

    with ThreadPoolExecutor(max_workers=min(8, len(queries))) as executor:
        futures = [executor.submit(_one, i) for i in range(len(queries))]
        return [f.result() for f in futures]


def soft_intersect(
    per_query: List[List[Tuple[FrameRef, float]]],
    min_match: int,
) -> List[Candidate]:
    """Giữ frame xuất hiện trong ít nhất min_match tập kết quả.

    Vì sao "mềm" chứ không giao cứng: một truy vấn nhiều ý ("người áo đỏ" +
    "cầm ô") hiếm khi có frame lọt top-k của cả hai vế, giao cứng thường ra rỗng.
    Cho phép thiếu một vài vế vẫn giữ được recall, trong khi điểm cộng dồn tự
    đẩy frame khớp nhiều vế lên trên.

    Điểm = tổng cosine của các query đã khớp, nên frame khớp 3/3 gần như luôn
    xếp trên frame khớp 2/3.

    Một query chỉ được tính MỘT lần cho mỗi frame, kể cả khi Milvus trả frame đó
    nhiều lần. Trùng lặp xảy ra thật khi collection đang được nạp dở (cùng một
    keyframe bị ghi hai bản); nếu cộng dồn thì frame trùng tự nhân đôi điểm và
    chiếm mất top đầu — đúng chỗ quyết định R@1.
    """
    agg: Dict[str, dict] = defaultdict(
        lambda: {"per_query": {}, "frame": None}
    )
    for q_idx, hits in enumerate(per_query):
        for frame, score in hits:
            slot = agg[frame_key(frame.video_id, frame.frame_idx)]
            slot["frame"] = frame
            # Bản trùng có thể lệch điểm chút ít; giữ bản cao nhất.
            prev = slot["per_query"].get(q_idx)
            if prev is None or score > prev:
                slot["per_query"][q_idx] = score

    out = [
        Candidate(
            frame=v["frame"],
            score=sum(v["per_query"].values()),
            matched_queries=sorted(v["per_query"]),
        )
        for v in agg.values()
        if len(v["per_query"]) >= min_match
    ]
    out.sort(key=lambda c: -c.score)
    return out


def search(
    encoder: Encoder,
    milvus: MilvusStore,
    elastic: ElasticStore,
    queries: List[str],
    filters: Filters,
    top_k: int,
    min_match: int = 1,
    read_api: Optional[ReadApiClient] = None,
    mongo: Optional[MongoStore] = None,
) -> List[Candidate]:
    """Late fusion cho MỘT giai đoạn: xếp hạng từng tín hiệu độc lập rồi gộp
    bằng RRF có trọng số.

    `queries` là các câu mô tả CÙNG một cảnh (câu chính + gợi ý), bình đẳng với
    nhau; `filters` là bộ lọc của cả giai đoạn, áp cho mọi câu.
    """
    text_idx = [i for i, q in enumerate(queries) if q.strip()]
    ocr = (filters.ocr or "").strip()
    asr = (filters.asr or "").strip()
    labels = filters.objects
    video_ids = filters.video_ids

    # Chỉ nhánh milvus biết keyframe_id/shot_id (Milvus trả kèm); nhánh ES chỉ
    # trả khoá, nên frame chỉ do OCR/ASR tìm ra phải dựng lại từ chính khoá đó.
    frames: Dict[str, FrameRef] = {}
    matched: Dict[str, List[int]] = {}

    def milvus_branch() -> List[str]:
        hits = retrieve_per_query(
            encoder,
            milvus,
            [queries[i] for i in text_idx],
            top_k,
            video_ids=video_ids or None,
            read_api=read_api,
        )
        keys = []
        # Chặn theo số câu CÓ CHỮ, không phải tổng số ô: ô gợi ý còn trống không
        # sinh hit vector nào, để nguyên thì 1 câu thật + 2 ô trống thành
        # min_match=2 và nhánh này luôn rỗng.
        for c in soft_intersect(hits, min(min_match, len(text_idx))):
            key = frame_key(c.frame.video_id, c.frame.frame_idx)
            frames[key] = c.frame
            matched[key] = [text_idx[q] for q in c.matched_queries]
            keys.append(key)
        return keys

    branches: Dict[str, Branch] = {}
    if text_idx:
        branches["milvus"] = milvus_branch
    if ocr:
        branches["ocr"] = lambda: elastic.search_ocr(ocr, top_k, video_ids)
    if asr:
        branches["asr"] = lambda: elastic.search_asr(asr, top_k, video_ids)

    # video_ids đóng HAI vai, giống objects ngay dưới đây. Đi cùng tín hiệu
    # khác thì chỉ là PHẠM VI (đã đẩy xuống milvus_branch/ocr/asr ở trên qua
    # tham số video_ids). Đứng MỘT MÌNH thì nó là thứ duy nhất còn lại để
    # retrieve — không có nhánh này, một dòng "chỉ chọn video" luôn trả rỗng
    # vì video_ids tự nó không phải tín hiệu xếp hạng cho milvus/ocr/asr/obj.
    video_alone = bool(video_ids) and not branches
    if video_alone and mongo is not None:

        def video_branch() -> List[str]:
            keys = []
            for fr in mongo.list_frames_by_video(video_ids):
                key = frame_key(fr.video_id, fr.frame_idx)
                frames[key] = fr
                keys.append(key)
            return keys

        branches["video"] = video_branch

    # objects đóng HAI vai. Đi cùng tín hiệu khác thì là bộ lọc cứng: một danh
    # sách nhãn là vị từ đúng/sai chứ không phải thang độ liên quan, mọi frame
    # khớp đều hoà nhau nên chấm điểm nó chỉ khiến frame vi phạm ràng buộc vượt
    # lên trên frame thoả mãn. Đứng MỘT MÌNH thì nó là thứ duy nhất còn
    # retrieve được, nên chuyển thành nhánh tìm toàn kho — không còn gì cho nó
    # thu hẹp nữa.
    obj_alone = bool(labels) and not branches
    if obj_alone:
        branches["obj"] = lambda: elastic.search_objects(labels, top_k, video_ids)

    fused = fused_search(branches, _WEIGHTS, settings.RRF_K)

    if labels and not obj_alone:
        # Lọc SAU khi gộp chứ không lọc trong từng nhánh: lọc trong nhánh thì
        # frame đã bị loại bên nhánh này vẫn chui vào qua nhánh kia.
        try:
            surviving = set(
                elastic.search_objects(labels, settings.ES_MAX_RESULT_WINDOW, video_ids)
            )
        except Exception as e:
            raise FilterUnavailable(repr(e))
        fused = [(key, score) for key, score in fused if key in surviving]

    return [
        Candidate(
            frame=frames.get(key) or _frame_from_key(key),
            score=score,
            matched_queries=matched.get(key, []),
        )
        for key, score in fused
    ]
