"""Căn chuỗi sự kiện theo thời gian bằng quy hoạch động, có chiết khấu theo
khoảng cách thời gian và tách nhiều chuỗi không trùng frame mỗi video.

Bài toán: mỗi giai đoạn j có một tập frame ứng viên trong cùng một video. Cần
chọn đúng một frame cho mỗi giai đoạn sao cho thứ tự thời gian tăng dần, và có
thể sinh NHIỀU chuỗi (không chỉ chuỗi điểm cao nhất) miễn không chuỗi nào dùng
lại frame của chuỗi khác trong cùng video — port từ
`search_module/api/core/module.py::chain_search_text` +
`search_module/api/core/ranking.py::chain_score`.

DP dùng công thức chiết khấu RIÊNG của nó
(`best[pi] + cscore * 0.5**(gap/half_life)`) chỉ để tìm đường đi tốt (candidate
generator) — điểm CUỐI CÙNG dùng để so sánh/xếp hạng giữa các chuỗi là
`chain_score()`, tính lại đối xứng theo mọi cặp liền kề SAU khi đã chọn xong
frame. Lý do tách hai công thức: DP không chiết khấu giai đoạn đầu (nó luôn là
"gốc" của đường đi), nên tự nó thiên vị chuỗi có giai đoạn mạnh nằm ở đầu —
điều này không nên ảnh hưởng tới thứ hạng giữa các chuỗi khác nhau.

Độ phức tạp DP: O(N * K^2) với N giai đoạn, K ứng viên mỗi giai đoạn — giữ
nguyên như bản trước khi có chiết khấu. Bước tách nhiều chuỗi thêm O(K log K)
để sort ứng viên theo điểm.
"""
from typing import List, Optional, Tuple

from core.schemas import Chain, FrameRef

NEG = float("-inf")


def chain_score(frames: List[Tuple[FrameRef, float]], half_life: int) -> float:
    """Điểm cuối cùng của một chuỗi ĐÃ CHỌN XONG frame: tổng điểm từng giai
    đoạn, chiết khấu đối xứng theo mọi cặp liền kề. Dùng để so sánh giữa các
    chuỗi — KHÔNG phải công thức DP tự dùng để tìm đường đi (xem module docstring)."""
    total = sum(score for _, score in frames)
    for (fa, _), (fb, _) in zip(frames, frames[1:]):
        total *= 0.5 ** ((fb.frame_idx - fa.frame_idx) / half_life)
    return total


def _dp_all_paths(
    stages: List[List[Tuple[FrameRef, float]]],
    min_gap: int,
    max_gap: int,
    half_life: int,
) -> Tuple[List[float], List[List[int]]]:
    """DP với chiết khấu. Trả (best, paths) cho MỌI ứng viên ở giai đoạn CUỐI —
    không chỉ điểm cao nhất — để bước sau backtrack ra nhiều chuỗi ứng viên.

    best[i] = điểm DP (chiết khấu riêng của DP) tốt nhất của chuỗi kết thúc ở
    ứng viên i của giai đoạn cuối. paths[i] = chỉ số ứng viên đã chọn ở TỪNG
    giai đoạn (cùng thứ tự `stages`, chỉ số CỤC BỘ trong từng giai đoạn).
    Trả ([], []) nếu không giai đoạn cuối nào còn ứng viên hợp lệ.
    """
    best = [score for _, score in stages[0]]
    paths: List[List[int]] = [[i] for i in range(len(stages[0]))]

    for j in range(1, len(stages)):
        prev_frames = stages[j - 1]
        curr = stages[j]
        new_best = [NEG] * len(curr)
        new_paths: List[Optional[List[int]]] = [None] * len(curr)

        for ci, (cf, cscore) in enumerate(curr):
            for pi, (pf, _) in enumerate(prev_frames):
                if best[pi] == NEG:
                    continue
                gap = cf.frame_idx - pf.frame_idx
                # Chặn dưới: hai giai đoạn khác nhau không thể là cùng một
                # khoảnh khắc. Chặn trên: hai sự kiện cách nhau quá xa thì gần
                # như chắc chắn không thuộc cùng một chuỗi hành động.
                if gap < min_gap or gap > max_gap:
                    continue
                decay = 0.5 ** (gap / half_life)
                total = best[pi] + cscore * decay
                if total > new_best[ci]:
                    new_best[ci] = total
                    new_paths[ci] = paths[pi] + [ci]

        best = new_best
        paths = new_paths
        if all(b == NEG for b in best):
            return [], []

    return best, paths


def align_video(
    video_id: str,
    stages: List[List[Tuple[FrameRef, float]]],
    min_gap: int,
    max_gap: int,
    half_life: int,
) -> List[Chain]:
    """Mọi chuỗi không trùng frame trong video này, sắp giảm dần theo
    `chain_score`. [] nếu video thiếu ứng viên ở bất kỳ giai đoạn nào, hoặc
    không ghép được chuỗi hợp lệ nào.

    Một giai đoạn (`len(stages) == 1`): không có bước chuyển nào nên mọi ứng
    viên tự thành một chuỗi 1-frame riêng, sắp theo đúng điểm gốc — tức bằng
    hệt thứ tự mode simi (xem
    docs/superpowers/specs/2026-08-12-chain-unify-design.md §3.5).
    """
    if not stages or any(len(s) == 0 for s in stages):
        return []

    # Sắp theo frame_idx để "đi tiến" có nghĩa và để đọc log dễ hơn.
    stages = [sorted(s, key=lambda x: x[0].frame_idx) for s in stages]

    best, paths = _dp_all_paths(stages, min_gap, max_gap, half_life)
    if not best:
        return []

    candidates: List[Tuple[float, List[Tuple[FrameRef, float]]]] = []
    for end in range(len(best)):
        if best[end] == NEG:
            continue
        frames = [stages[j][idx] for j, idx in enumerate(paths[end])]
        candidates.append((chain_score(frames, half_life), frames))

    # Tham lam theo điểm giảm dần: chuỗi nào dùng frame_idx đã bị chuỗi trước
    # "chiếm" trong CÙNG video thì bỏ qua — một video có nhiều sự kiện tương tự
    # trả về nhiều chuỗi thay vì chỉ một, ảnh hưởng trực tiếp R@5/R@20.
    candidates.sort(key=lambda c: -c[0])
    taken: set = set()
    chains: List[Chain] = []
    for score, frames in candidates:
        fids = {fr.frame_idx for fr, _ in frames}
        if fids & taken:
            continue
        taken |= fids
        chains.append(Chain(video_id=video_id, frames=[fr for fr, _ in frames], score=score))
    return chains
