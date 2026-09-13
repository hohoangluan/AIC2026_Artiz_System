"""Rewrite truy vấn bằng Gemini, dùng chung cho cả hai mode.

Phần khó không phải hình dạng đầu ra mà là dịch Việt→Anh rồi ép về ngôn ngữ thị
giác mà SigLIP hiểu — một dòng mô tả là một dòng mô tả, dù nó là gợi ý của simi
hay giai đoạn của chain.
"""
from typing import List, Optional

from config import settings
from core.llm.cache import LLMCache
from core.llm.gemini import GeminiClient, parse_json_block
from core.llm import prompts
from core.models.translate import translate_or_none


def _strings(value: object, field: str) -> Optional[List[str]]:
    """Kiểm tra output của model đúng hình dạng mong đợi.

    Không tin output LLM: sai kiểu thì trả None để nơi gọi lùi về query gốc,
    thay vì đẩy dữ liệu hỏng xuống encoder.
    """
    if not isinstance(value, dict):
        return None
    items = value.get(field)
    if not isinstance(items, list):
        return None
    out = [s.strip() for s in items if isinstance(s, str) and s.strip()]
    return out or None


def rewrite_queries(
    description: str,
    client: GeminiClient,
    cache: Optional[LLMCache],
    model: str,
    n: int = 3,
) -> Optional[List[str]]:
    """Mô tả sự kiện -> nhiều cụm mô tả thị giác tiếng Anh. None nếu thất bại."""
    # "v2" là version của prompts.REWRITE_QUERY. Cache sống ở Mongo qua cả
    # restart, nên sửa prompt mà không đổi khoá thì mọi câu đã hỏi trước đó vẫn
    # trả về kết quả của prompt cũ — sửa xong trông như không có tác dụng.
    key = cache.key(model, "rewrite:v2:%d" % n, description) if cache else None
    if cache:
        hit = cache.get(key)
        if hit is not None:
            return hit

    # Một lượt duy nhất, cắt ở GEMINI_REWRITE_TIMEOUT. Không thử lại: thử lại
    # là trả thêm đúng ngần ấy giây nữa trước khi tới được đường dự phòng, mà
    # đường dự phòng chỉ tốn 0,34s.
    text = client.generate(
        model,
        prompts.REWRITE_QUERY.format(n=n, description=description),
        timeout=settings.GEMINI_REWRITE_TIMEOUT,
    )

    if text is None:
        # Gemini quá hạn/im hẳn -> dịch bằng model tại chỗ.
        # KHÔNG ghi vào cache: bản dịch này thô hơn hẳn, cache lại thì câu đó
        # vĩnh viễn dùng bản thô kể cả sau khi Gemini khoẻ lại.
        # Chỉ lùi ở ĐÂY chứ không lùi khi output sai hình dạng: Gemini trả lời
        # được nghĩa là nó đang khoẻ, sai hình dạng là chuyện của prompt.
        local = translate_or_none(description)
        return [local] if local else None

    out = _strings(parse_json_block(text), "queries")
    if out is None:
        return None

    out = out[:n]
    if cache:
        cache.put(key, out)
    return out
