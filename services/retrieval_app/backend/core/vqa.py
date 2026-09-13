"""Sinh câu trả lời cho Q&A bằng Gemini, đọc trực tiếp frame ảnh.

Đề chấm cả ba điều kiện cùng lúc: đúng video, đúng khoảng frame, đúng answer.
Nên answer bắt buộc phải suy ra từ hình ảnh — không được đoán từ metadata.
"""
from typing import List, Optional

from core import video as video_util
from core.context import Context
from core.llm.gemini import GeminiClient, parse_json_block
from core.llm import prompts
from core.schemas import FrameRef, QaAnswer


def _load_frames(ctx: Context, frame: FrameRef, window: int, count: int) -> List[bytes]:
    """Lấy vài frame quanh candidate làm bằng chứng.

    Một frame đơn lẻ thường không đủ để đếm người hay nhận ra hành động; vài frame
    liền kề cho model thấy chuyển động. Nhưng ảnh là phần tốn token nhất nên giữ
    số lượng nhỏ.
    """
    total = video_util.frame_count(frame.video_id)
    if total is not None:
        step = max(1, (2 * window) // max(1, count - 1)) if count > 1 else 1
        idxs = video_util.neighbor_indices(frame.frame_idx, window, window, step, total)[:count]
        frames = video_util.read_frames(frame.video_id, idxs)
        if frames:
            return [b for _, b in frames]

    # Không đọc được mp4 thì lùi về ảnh keyframe có sẵn trên đĩa.
    path = ctx.mongo.resolve_image_path(frame.video_id, frame.frame_idx)
    if path is None:
        return []
    with open(str(path), "rb") as fh:
        return [fh.read()]


def answer_one(
    ctx: Context,
    client: GeminiClient,
    model: str,
    frame: FrameRef,
    question: str,
    lang: str = "Vietnamese",
    window: int = 30,
    n_frames: int = 3,
) -> Optional[QaAnswer]:
    """Trả lời cho đúng một candidate. None nếu không đọc được ảnh hoặc gọi hỏng."""
    images = _load_frames(ctx, frame, window, n_frames)
    if not images:
        return None

    text = client.generate(
        model,
        prompts.ANSWER_QUESTION.format(question=question, lang=lang),
        images=images,
    )
    data = parse_json_block(text)
    if not isinstance(data, dict):
        return None

    answer = (data.get("answer") or "").strip()
    if not answer:
        # Model tự nhận không đủ thông tin. Bỏ qua thay vì nộp dòng rỗng — answer
        # rỗng chắc chắn sai mà vẫn chiếm một suất trong giỏ 100 dòng.
        return None

    try:
        confidence = float(data.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0

    return QaAnswer(
        frame=frame,
        answer=answer,
        confidence=max(0.0, min(1.0, confidence)),
        evidence_frames=[frame.frame_idx],
    )
