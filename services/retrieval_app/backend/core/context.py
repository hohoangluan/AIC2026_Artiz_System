"""Context: gói sẵn encoder + các store, tiêm vào mọi solver.

Nhờ đó không solver nào phải tự mở kết nối DB hay tự nạp model — đúng nguyên tắc
"core/stores là kênh database duy nhất".
"""
from typing import Optional

from config import settings
from core.llm.cache import LLMCache
from core.llm.gemini import GeminiClient
from core.models.base import Encoder
from core.models.registry import get_encoder
from core.read_api import ReadApiClient
from core.stores.elastic import ElasticStore
from core.stores.milvus import MilvusStore
from core.stores.mongo import MongoStore
from submission.dres import DresClient


class Context:
    def __init__(self):
        self.milvus = MilvusStore()
        self.elastic = ElasticStore()
        self.mongo = MongoStore()
        self.gemini = GeminiClient()
        self.llm_cache = LLMCache(self.mongo)
        self.dres = DresClient()
        self.read_api = ReadApiClient()

    def encoder(self) -> Encoder:
        """Encoder retrieval theo config/models.yaml. Một model cho cả hai mode."""
        return get_encoder(settings.RETRIEVER)

    def gpu_status(self) -> list:
        """Các model đang thường trú trên GPU. Rỗng khi chưa nạp được cái nào.

        Không tự nạp model — /health phải trả lời được cả khi máy hết VRAM.
        """
        from core.models import registry, translate

        return [m.status() for m in (registry.loaded(settings.RETRIEVER), translate.loaded()) if m is not None]

    def llm_model(self, role: str) -> Optional[str]:
        """Tên model Gemini cho một vai trò ("rewriter"/"vlm"), None nếu chưa cấu hình."""
        return settings.MODEL_CONFIG.get("llm", {}).get(role)


_ctx: Optional[Context] = None


def get_context() -> Context:
    """Singleton — model và kết nối DB chỉ khởi tạo một lần cho cả tiến trình."""
    global _ctx
    if _ctx is None:
        _ctx = Context()
    return _ctx
