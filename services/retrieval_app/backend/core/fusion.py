"""Late fusion — gộp nhiều nhánh retrieval độc lập bằng Reciprocal Rank Fusion.

Port từ `search_module/api/core/fusion.py`. Khác duy nhất: chạy đồng thời bằng
ThreadPoolExecutor thay vì asyncio, vì backend này sync toàn bộ (Python 3.8,
mọi client store đều blocking).
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Tuple

from core.errors import RetrievalUnavailable

Branch = Callable[[], List[str]]


def rrf_fuse(
    ranked: Dict[str, List[str]], weights: Dict[str, float], k: int
) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion trên các danh sách frame_key đã xếp hạng.

    Dùng THỨ HẠNG chứ không dùng điểm: cosine của SigLIP quanh 0,1 còn BM25
    không chặn trên, nên mọi phép cộng điểm thô đều bị nhánh có thang lớn hơn
    lấn át (~100 lần). Chỉ TỈ LỆ giữa các weight ảnh hưởng tới thứ tự — nhân cả
    ba lên 10 không đổi gì.
    """
    scores = defaultdict(float)
    for branch, frame_keys in ranked.items():
        weight = weights.get(branch, 0.0)
        if not weight:
            continue
        for rank, key in enumerate(frame_keys, start=1):
            scores[key] += weight / (k + rank)
    # Khoá tăng dần làm tiêu chí phá hoà: điểm bằng nhau xảy ra rất thường xuyên,
    # thứ tự không ổn định thì cùng một truy vấn trả hai thứ hạng khác nhau.
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def fused_search(
    branches: Dict[str, Branch], weights: Dict[str, float], k: int
) -> List[Tuple[str, float]]:
    """Chạy mọi nhánh đồng thời rồi gộp thứ hạng.

    Nhánh là bất kỳ callable nào trả về danh sách frame_key đã xếp hạng, nên cả
    tầng fusion test được bằng list thuần — không cần Milvus, ES hay torch.

    Điểm số cố tình KHÔNG đi qua ranh giới này: RRF chỉ ăn thứ hạng, mang điểm
    qua chỉ mời người sau cộng chúng lại và tái tạo đúng vấn đề thang đo ở trên.
    """
    if not branches:
        return []

    names = list(branches)
    with ThreadPoolExecutor(max_workers=len(names)) as executor:
        futures = [executor.submit(branches[n]) for n in names]
        results = []
        for future in futures:
            # BaseException chứ không phải Exception: CancelledError không thuộc
            # Exception, để lọt là nó chui thẳng vào rrf_fuse dưới dạng "kết quả".
            try:
                results.append(future.result())
            except BaseException as e:
                results.append(e)

    failed = [n for n, r in zip(names, results) if isinstance(r, BaseException)]
    if failed:
        # Phục vụ các nhánh còn sống còn tệ hơn báo lỗi: nơi gọi không phân biệt
        # được "nhánh này không khớp gì" với "nhánh này đang chết".
        first = next(r for r in results if isinstance(r, BaseException))
        raise RetrievalUnavailable("nhanh loi: %s (%r)" % (", ".join(failed), first))

    return rrf_fuse(dict(zip(names, results)), weights, k)
