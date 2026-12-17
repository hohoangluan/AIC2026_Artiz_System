"""Dịch truy vấn Việt→Anh bằng model dịch tại chỗ (envit5).

Trước đây gọi Gemini để rewrite rồi lùi về model dịch khi Gemini treo. Giờ bỏ
Gemini luôn, chỉ dùng model dịch: nhanh hơn (~0,34s vs 0,7–1,2s), không phụ
thuộc mạng, không tốn quota. Chất lượng thua Gemini ở câu không dấu và câu dài,
nhưng đủ dùng cho SigLIP.
"""
from typing import List, Optional

from core.models.translate import translate_or_none


def rewrite_queries(
    description: str,
    n: int = 1,
) -> Optional[List[str]]:
    """Mô tả tiếng Việt -> bản dịch tiếng Anh. None nếu thất bại."""
    local = translate_or_none(description)
    return [local] if local else None
