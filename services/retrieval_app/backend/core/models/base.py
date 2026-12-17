"""Giao diện chung cho mọi model mã hoá (encoder).

Thêm model mới = thêm một file implement lớp này + một dòng trong registry.py.
Không phải sửa gì trong core/search.py.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from abc import ABC, abstractmethod
from typing import List

import numpy as np


# PyTorch giữ một handle cuBLAS (tốn VRAM) cho MỖI luồng đang sống; /search mở luồng mới cho từng
# nhánh × giai đoạn × người dùng nên VRAM phình theo tải rồi OOM (503, gặp thật 2026-12-17).
_gpu_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")


def on_gpu_thread(f):
    @wraps(f)
    def run(*args):
        return _gpu_thread.submit(f, *args).result()
    return run


class Encoder(ABC):
    """Mã hoá text/ảnh về cùng một không gian vector với embedding đã index.

    dim và collection đi liền nhau có chủ đích: nếu để rời, rất dễ encode bằng
    model này rồi search vào collection của model khác. Milvus không báo lỗi khi
    hai bên trùng số chiều — nó chỉ trả về kết quả rác.
    """

    name: str
    dim: int
    collection: str

    @abstractmethod
    def encode_text(self, texts: List[str]) -> np.ndarray:
        """Trả mảng (len(texts), dim) đã chuẩn hoá L2."""

    @abstractmethod
    def encode_image(self, images: List) -> np.ndarray:
        """Trả mảng (len(images), dim) đã chuẩn hoá L2. images là list PIL.Image."""


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Chuẩn hoá L2 theo hàng.

    Bắt buộc vì embedding trong Milvus đã chuẩn hoá (đã kiểm tra: norm = 1.0) và
    metric là COSINE. Quên bước này thì thứ hạng vẫn đúng nhưng điểm số lệch,
    khiến ngưỡng lọc và việc cộng điểm giữa nhiều query sai lệch.
    """
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-12)
