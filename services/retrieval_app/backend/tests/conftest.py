"""Cấu hình chung cho test.

Chia hai tầng có chủ đích:
  - unit  : không chạm DB, không nạp model. Chạy vài giây, dùng khi sửa thuật toán.
  - integration (marker "live"): chạy thật vào Mongo/ES/Milvus + SigLIP.
    Tự bỏ qua nếu store nào chưa sẵn sàng, để test unit không đỏ oan khi DB tắt.
"""
import os
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
# .pydeps là nơi cài dependency riêng (host không cho pip install toàn cục).
sys.path.insert(0, str(BACKEND / ".pydeps"))
sys.path.insert(0, str(BACKEND))
# Ba nhánh caption cần model bge/viemb + Milvus thật mà stub unit không có; .env bật (w=3) làm 21 test unit đỏ oan.
os.environ["RRF_W_CAPTION"] = "0"


def pytest_configure(config):
    config.addinivalue_line("markers", "live: can Mongo/ES/Milvus dang chay")


def _stores_ready() -> bool:
    try:
        from config import settings
        from core.stores.elastic import ElasticStore
        from core.stores.milvus import MilvusStore
        from core.stores.mongo import MongoStore

        if MongoStore().frames.estimated_document_count() == 0:
            return False
        if ElasticStore().count() == 0:
            return False
        # Tên collection theo retriever ĐANG CẤU HÌNH (models.yaml), không chép
        # cứng: gác bằng "siglip_frames" trong khi retriever đã là siglip2 làm
        # TOÀN BỘ live suite skip câm — collection cũ còn tồn tại nhưng 0 row.
        return MilvusStore().row_count("%s_frames" % settings.RETRIEVER) > 0
    except Exception:
        return False


@pytest.fixture(scope="session")
def live():
    if os.environ.get("SKIP_LIVE"):
        pytest.skip("SKIP_LIVE duoc bat")
    if not _stores_ready():
        pytest.skip("Mongo/ES/Milvus chua san sang hoac rong")
    from core.context import get_context

    return get_context()
