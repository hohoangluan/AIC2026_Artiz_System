"""Một cửa vào duy nhất cho /search.

Đầu vào là danh sách GIAI ĐOẠN theo thứ tự thời gian. Mỗi giai đoạn là một cảnh
tả bằng nhiều câu bình đẳng: mỗi câu retrieve độc lập, `soft_intersect` giao lại
(điểm = tổng cosine các câu đã khớp), rồi RRF với nhánh OCR/ASR của chính giai
đoạn đó — toàn bộ phần này nằm trong `retrieval.search()`. Sau đó `align_video`
căn thời gian giữa các giai đoạn, trả chuỗi nguyên khối (có thể NHIỀU chuỗi mỗi
video).

Không còn `mode`: MỘT giai đoạn nhiều câu chính là mode `simi` cũ — align_video
tự nhiên biến mỗi ứng viên thành một chuỗi 1 frame, đúng thứ tự RRF. Giữ hai
đường là giữ hai tên gọi cho một thứ (xem
docs/superpowers/specs/2026-08-12-stage-hints-design.md §2).

Bài toán đem nộp (KIS/Q&A/TRAKE) không xuất hiện ở đây: nó chỉ quyết định định
dạng nộp và đã nằm trong giỏ đáp án. Nhờ vậy tìm bằng chuỗi 3 giai đoạn rồi chỉ
nộp một frame theo format KIS là chuyện hợp lệ và không cần code riêng.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

from config import settings
from core import video
from core.align import align_video
from core.context import Context
from core.retrieval import search
from core.schemas import Candidate, Chain, FrameRef, SearchRequest, SearchResponse


def solve(req: SearchRequest, ctx: Context) -> SearchResponse:
    """Mỗi giai đoạn fuse ĐỘC LẬP rồi DP căn thời gian.

    Các giai đoạn chạy SONG SONG: chúng không phụ thuộc nhau, và đo được thời
    gian tuần tự tăng gần tuyến tính theo số giai đoạn (2026-08-12: 1 giai đoạn
    0,76s -> 3 giai đoạn 3,99s). Ba tầng song song lồng nhau — giai đoạn (đây)
    > nhánh milvus/ocr/asr (`fusion.fused_search`) > từng câu trong một giai
    đoạn (`retrieval.retrieve_per_query`) — nên một giai đoạn nặng không giữ
    chân các giai đoạn còn lại, và gợi ý của một giai đoạn không nối đuôi câu
    chính của nó.

    Encoder lấy MỘT lần TRƯỚC khi mở pool: `registry.get_encoder` nạp lười và
    không khoá, gọi đồng thời lúc chưa nạp sẽ dựng hai model trên cùng một GPU.

    Sai video là toàn bộ truy vấn bằng 0 (§9.4 đề), nên chỉ xét những video có
    ứng viên ở TẤT CẢ các giai đoạn — video thiếu dù một giai đoạn cũng không
    thể đúng (xem core/align.py::align_video).
    """
    encoder = ctx.encoder()

    def _stage(st) -> List[Candidate]:
        return search(
            encoder=encoder, milvus=ctx.milvus, elastic=ctx.elastic,
            queries=st.queries, filters=st.filters,
            top_k=req.top_k, min_match=st.effective_min_match(),
            read_api=ctx.read_api, mongo=ctx.mongo,
        )

    if len(req.stages) == 1:
        per_stage: List[List[Candidate]] = [_stage(req.stages[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(8, len(req.stages))) as executor:
            # map giữ ĐÚNG thứ tự giai đoạn dù thứ tự hoàn thành khác nhau —
            # per_stage[i] phải là giai đoạn i, không phải cái xong trước.
            per_stage = list(executor.map(_stage, req.stages))

    n_stages = len(req.stages)
    if n_stages == 1:
        # Không có bước chuyển DP nào, nên align_video chỉ bọc mỗi ứng viên thành
        # một chuỗi 1 frame theo đúng điểm gốc. Sắp và CẮT trước rồi mới dựng
        # Chain: dựng đủ rồi vứt khiến chi phí bám theo `top_k` (5000) thay vì
        # theo số kết quả người dùng thấy (100) — đo 2026-08-13, đây là khoản CPU
        # lớn nhất của một lượt /search (0,171s trong 0,449s).
        ranked = sorted(per_stage[0], key=lambda c: -c.score)
        total = len(ranked)
        results = [
            Chain(video_id=c.frame.video_id, frames=[c.frame], score=c.score)
            for c in ranked[: req.limit]
        ]
    else:
        by_video: Dict[str, List[List[Tuple[FrameRef, float]]]] = defaultdict(
            lambda: [[] for _ in range(n_stages)]
        )
        for stage_idx, candidates in enumerate(per_stage):
            for c in candidates:
                by_video[c.frame.video_id][stage_idx].append((c.frame, c.score))

        chains = []
        for video_id, stages in by_video.items():
            chains.extend(
                align_video(video_id, stages, req.min_gap, req.max_gap, settings.CHAIN_DECAY_HALF_LIFE)
            )

        chains.sort(key=lambda c: -c.score)
        total = len(chains)
        # Cắt về đúng trần 100 của đề ngay tại đây để tầng trên không phải nhớ luật này.
        results = chains[: req.limit]
    for c in results:
        c.image_urls = [video.image_url(c.video_id, f.frame_idx) for f in c.frames]

    return SearchResponse(chains=results, total=total)
