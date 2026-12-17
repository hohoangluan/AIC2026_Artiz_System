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
import io
from typing import Dict, List, Optional, Tuple

from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
from PIL import Image

from config import settings
from core import video
from core.errors import FilterUnavailable
from core.fusion import Branch, fused_search
from core.models.base import Encoder, l2_normalize
from core.models.registry import get_encoder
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
    "cap_bm25": settings.RRF_W_CAPTION,
    "cap_bge": settings.RRF_W_CAPTION,
    "cap_viemb": settings.RRF_W_CAPTION,
    "obj": 1.0,
    "video": 1.0,
}


def frame_key(video_id: str, frame_idx: int) -> str:
    """Khoá định danh một frame, dùng nhất quán ở mọi nơi cần gom/giao tập."""
    return "%s:%d" % (video_id, frame_idx)


def _frame_from_key(key: str) -> FrameRef:
    video_id, frame_idx = key.rsplit(":", 1)
    return FrameRef(video_id=video_id, frame_idx=int(frame_idx))


def _search_vectors(
    encoder: Encoder,
    milvus: MilvusStore,
    vectors: np.ndarray,
    top_k: int,
    video_ids: Optional[List[str]],
    read_api: Optional[ReadApiClient],
) -> List[List[Tuple[FrameRef, float]]]:
    """Tìm song song cho từng vector đã encode sẵn — dùng chung cho câu chữ
    (encode_text) lẫn ảnh mẫu (encode_image), hai đường encode khác nhau nhưng
    cùng một cách tìm/song song hoá sau đó.

    `read_api`: khi bị giới hạn ĐÚNG MỘT video_id, đi qua AIC2026 Read API
    (services/indexing, xem core/read_api.py) thay vì Milvus tại chỗ — theo yêu cầu người
    dùng (2026-08-09). 0 hoặc ≥2 video vẫn qua Milvus như cũ. Không phải phụ
    thuộc bắt buộc: lỗi thì lùi về Milvus tại chỗ ngay, không làm hỏng cả lượt
    tìm kiếm.
    """

    def _one(i: int) -> List[Tuple[FrameRef, float]]:
        if read_api is not None and video_ids and len(video_ids) == 1:
            try:
                return read_api.search_vector(encoder.name, vectors[i], video_ids[0], top_k)
            except (ReadApiError, httpx.RequestError):
                pass
        return milvus.search(encoder.collection, vectors[i], top_k, video_ids)

    if len(vectors) == 1:
        return [_one(0)]

    with ThreadPoolExecutor(max_workers=min(8, len(vectors))) as executor:
        futures = [executor.submit(_one, i) for i in range(len(vectors))]
        return [f.result() for f in futures]


def retrieve_per_query(
    encoder: Encoder,
    milvus: MilvusStore,
    queries: List[str],
    top_k: int,
    video_ids: Optional[List[str]] = None,
    read_api: Optional[ReadApiClient] = None,
    translations: Optional[Dict[str, str]] = None,
) -> List[List[Tuple[FrameRef, float]]]:
    """Chạy retrieval cho từng query, trả kết quả tách riêng theo query.

    Encode cả lô một lần thay vì lặp từng câu: SigLIP xử lý theo batch nhanh hơn
    nhiều so với gọi lần lượt. Tìm kiếm Milvus chạy song song nếu có nhiều query
    (`_search_vectors`).

    `translations` ({câu: bản dịch}): câu có bản dịch thì vector = chuẩn hoá(vec
    câu + vec bản dịch), vẫn là MỘT vế — không thành vế riêng trong
    soft_intersect, vì bản dịch nói lại đúng ý câu gốc. Đo 2026-09-23 (120 câu,
    8,6k frame): hơn cả dùng riêng câu Việt lẫn riêng bản dịch — câu đầy đủ
    R@10 75,8 → 82,5; câu gõ vội R@5 55,8 → 57,5, trong khi thay hẳn bằng bản
    dịch (✨) còn tụt xuống 49,2.
    """
    if not queries:
        return []
    extra = [i for i, q in enumerate(queries) if q in (translations or {})]
    encoded = encoder.encode_text(queries + [translations[queries[i]] for i in extra])
    vectors = encoded[: len(queries)]
    if extra:
        vectors[extra] = l2_normalize(vectors[extra] + encoded[len(queries):])
    return _search_vectors(encoder, milvus, vectors, top_k, video_ids, read_api)


def retrieve_per_image(
    encoder: Encoder,
    milvus: MilvusStore,
    images: List[Image.Image],
    top_k: int,
    video_ids: Optional[List[str]] = None,
    read_api: Optional[ReadApiClient] = None,
) -> List[List[Tuple[FrameRef, float]]]:
    """Như `retrieve_per_query`, nhưng đầu vào là ảnh mẫu (encode_image) thay vì
    câu chữ (encode_text) — dùng cho tìm-bằng-ảnh (kéo-thả một frame vào giai
    đoạn để tìm cảnh tương tự)."""
    if not images:
        return []
    vectors = encoder.encode_image(images)
    return _search_vectors(encoder, milvus, vectors, top_k, video_ids, read_api)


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
    agg: Dict[tuple, tuple] = {}  # (video_id, frame_idx) -> (frame, {chỉ số câu: điểm})
    for q_idx, hits in enumerate(per_query):
        for frame, score in hits:
            key = (frame.video_id, frame.frame_idx)
            if key not in agg:
                agg[key] = (frame, {q_idx: score})
                continue
            # Bản trùng có thể lệch điểm chút ít; giữ bản cao nhất.
            scores = agg[key][1]
            scores[q_idx] = max(score, scores.get(q_idx, score))

    out = [
        Candidate(
            frame=frame,
            score=sum(scores.values()),
            matched_queries=sorted(scores),
        )
        for frame, scores in agg.values()
        if len(scores) >= min_match
    ]
    out.sort(key=lambda c: -c.score)
    return out


def prepare_search(
    encoder: Encoder,
    milvus: MilvusStore,
    elastic: ElasticStore,
    queries: List[str],
    filters: Filters,
    top_k: int,
    min_match: int = 1,
    read_api: Optional[ReadApiClient] = None,
    mongo: Optional[MongoStore] = None,
    image_refs: Optional[List[FrameRef]] = None,
    translations: Optional[Dict[str, str]] = None,
    asr_mode: str = "current",
):
    """Late fusion cho MỘT giai đoạn: xếp hạng từng tín hiệu độc lập rồi gộp
    bằng RRF có trọng số.

    `queries` là các câu mô tả CÙNG một cảnh (câu chính + gợi ý), bình đẳng với
    nhau; `filters` là bộ lọc của cả giai đoạn, áp cho mọi câu. `image_refs`
    (ảnh mẫu, kéo-thả một frame) là VẾ THÊM cho nhánh milvus, bình đẳng với các
    câu chữ — mỗi ảnh cũng góp một tập hit riêng vào `soft_intersect`, chỉ khác
    đường encode (encode_image thay vì encode_text).
    """
    text_idx = [i for i, q in enumerate(queries) if q.strip()]
    image_refs = image_refs or []
    ocr = (filters.ocr or "").strip()
    asr = (filters.asr or "").strip()
    labels = filters.objects
    video_ids = filters.video_ids

    # Đọc ảnh mẫu NGAY Ở ĐÂY, TRƯỚC khi vào branches/fused_search — không phải
    # bên trong milvus_branch. `fused_search` chạy mọi nhánh qua ThreadPoolExecutor
    # và BỌC MỌI lỗi thành `RetrievalUnavailable` (503, "thử lại sau"), nhưng ảnh
    # hỏng là lỗi CỦA CLIENT (frame_idx sai) → phải là `ValueError` (400, xem
    # main.py). Đọc eager ở luồng gọi chính thì ValueError thoát thẳng, chưa kịp
    # vào tay fused_search để bị bọc nhầm thành lỗi hạ tầng.
    images = []
    for ref in image_refs:
        raw = video.get_jpeg(ref.video_id, ref.frame_idx)
        if raw is None:
            raise ValueError("Không đọc được ảnh mẫu %s:%d" % (ref.video_id, ref.frame_idx))
        images.append(Image.open(io.BytesIO(raw)).convert("RGB"))

    # Chỉ nhánh milvus biết keyframe_id/shot_id (Milvus trả kèm); nhánh ES chỉ
    # trả khoá, nên frame chỉ do OCR/ASR tìm ra phải dựng lại từ chính khoá đó.
    frames: Dict[str, FrameRef] = {}
    matched: Dict[str, List[int]] = {}

    def milvus_branch() -> List[str]:
        text_hits = retrieve_per_query(
            encoder,
            milvus,
            [queries[i] for i in text_idx],
            top_k,
            video_ids=video_ids or None,
            read_api=read_api,
            translations=translations,
        )
        image_hits = retrieve_per_image(
            encoder, milvus, images, top_k, video_ids=video_ids or None, read_api=read_api,
        )
        hits = text_hits + image_hits
        keys = []
        # Chặn theo số vế THẬT (câu có chữ + ảnh), không phải tổng số ô: ô gợi ý
        # còn trống không sinh hit vector nào, để nguyên thì 1 câu thật + 2 ô
        # trống thành min_match=2 và nhánh này luôn rỗng.
        for c in soft_intersect(hits, min(min_match, len(text_idx) + len(image_refs))):
            key = frame_key(c.frame.video_id, c.frame.frame_idx)
            frames[key] = c.frame
            # matched_queries là chỉ số vào `hits` (text rồi tới ảnh nối đuôi) —
            # chỉ giữ phần trỏ về CÂU CHỮ thật (q < len(text_idx)) vì trường này
            # chỉ có nghĩa để UI tô sáng câu chữ đã khớp, ảnh không có ô để tô.
            matched[key] = [text_idx[q] for q in c.matched_queries if q < len(text_idx)]
            keys.append(key)
        return keys

    branches: Dict[str, Branch] = {}
    if text_idx or image_refs:
        branches["milvus"] = milvus_branch
    if text_idx and settings.RRF_W_CAPTION:
        cap_queries = [queries[i] for i in text_idx]

        def caption_vector_branch(model: str) -> List[str]:
            hits = retrieve_per_query(get_encoder(model), milvus, cap_queries, top_k, video_ids=video_ids or None)
            keys = []
            for c in soft_intersect(hits, min(min_match, len(cap_queries))):
                key = frame_key(c.frame.video_id, c.frame.frame_idx)
                frames.setdefault(key, c.frame)
                keys.append(key)
            return keys

        branches["cap_bm25"] = lambda: elastic.search_caption(" ".join(cap_queries), top_k, video_ids)
        branches["cap_bge"] = lambda: caption_vector_branch("bge")
        branches["cap_viemb"] = lambda: caption_vector_branch("viemb")
    if ocr:
        branches["ocr"] = lambda: elastic.search_ocr(ocr, top_k, video_ids)
    if asr:
        branches["asr"] = lambda: (
            elastic.search_asr(asr, top_k, video_ids) if asr_mode == "current"
            else elastic.search_asr(asr, top_k, video_ids, mode=asr_mode)
        )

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

    surviving = None
    if labels and not obj_alone:
        # Lọc SAU khi gộp chứ không lọc trong từng nhánh: lọc trong nhánh thì
        # frame đã bị loại bên nhánh này vẫn chui vào qua nhánh kia.
        try:
            surviving = set(
                elastic.search_objects(labels, settings.ES_MAX_RESULT_WINDOW, video_ids)
            )
        except Exception as e:
            raise FilterUnavailable(repr(e))

    def candidates(fused):
        if surviving is not None:
            fused = [(key, score) for key, score in fused if key in surviving]
        return [
            Candidate(
                frame=frames.get(key) or _frame_from_key(key),
                score=score,
                matched_queries=matched.get(key, []),
            )
            for key, score in fused
        ]

    return branches, candidates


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
    image_refs: Optional[List[FrameRef]] = None,
    translations: Optional[Dict[str, str]] = None,
    asr_mode: str = "current",
) -> List[Candidate]:
    """Retrieve one stage with the selected ASR scorer (Current by default)."""
    branches, candidates = prepare_search(
        encoder, milvus, elastic, queries, filters, top_k, min_match,
        read_api, mongo, image_refs, translations, asr_mode,
    )
    return candidates(fused_search(branches, _WEIGHTS, settings.RRF_K))
