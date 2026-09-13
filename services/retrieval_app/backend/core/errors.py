"""Lỗi hạ tầng của đường tìm kiếm, tách khỏi ValueError (payload sai → 400).

Cả hai đều thành 503 ở main.py: chúng nghĩa là "thử lại sau", không phải "client
gửi sai". Tách làm hai lớp để log nói được hỏng ở đâu — nhánh retrieval hay bước
lọc object.
"""


class RetrievalUnavailable(Exception):
    """Một nhánh retrieval được yêu cầu nhưng không chạy được."""


class FilterUnavailable(Exception):
    """Bộ lọc object được yêu cầu nhưng không chạy được."""
