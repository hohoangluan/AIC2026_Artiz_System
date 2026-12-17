"""SigLIP so400m và SigLIP2 so400m — hai retriever, cùng kiến trúc, cùng 1152 chiều.

Cùng dùng `AutoModel`/`AutoTokenizer` với y hệt tham số, nên SigLIP2 chỉ khác ba
thuộc tính lớp. Đo 2026-08-11: siglip_frames 178.035 rows, siglip2_frames 177.321
(~99,6%), clip32 177.321, beit3 714.

⚠️ `collection` phải đi liền với `model_id`: vector ảnh trong mỗi collection do
model tương ứng sinh ra, encode bằng model này rồi search collection của model kia
vẫn chạy và vẫn trả 200 — chỉ có kết quả là rác.
"""
import os
import time
from typing import List

import numpy as np

from config import settings
from core.models.base import Encoder, l2_normalize, on_gpu_thread


class SigLIPEncoder(Encoder):
    name = "siglip"
    dim = 1152
    collection = "siglip_frames"
    model_id = "google/siglip-so400m-patch14-384"

    def __init__(self, device: str = None):
        # Phải set HF_HOME TRƯỚC khi import transformers, nếu không nó đọc cache
        # mặc định ở ~/.cache (rỗng) và cố tải lại 3,3 GB.
        os.environ.setdefault("HF_HOME", settings.HF_HOME)
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = device or settings.pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        dtype = getattr(torch, settings.MODEL_DTYPE)
        model = AutoModel.from_pretrained(self.model_id, torch_dtype=dtype)
        # Đo phần VRAM của RIÊNG model này bằng chênh lệch trước/sau khi nạp:
        # memory_allocated() là số của cả card, nên hai model ở chung một card sẽ
        # cùng báo tổng — đọc vào tưởng mỗi cái giữ ngần ấy.
        before = torch.cuda.memory_allocated(self.device) if self.device.startswith("cuda") else 0
        try:
            self.model = model.to(self.device).eval()
        except torch.cuda.OutOfMemoryError as e:
            # Máy dùng chung: VRAM có thể bị chiếm mất giữa lúc chọn card và lúc
            # nạp. KHÔNG lùi về CPU (xem GpuUnavailableError) — ném lỗi để nơi
            # gọi (registry) không cache instance này, request sau tự thử lại
            # pick_device() với trạng thái VRAM mới.
            torch.cuda.empty_cache()
            raise settings.GpuUnavailableError(
                "Het VRAM tren %s giua luc nap model: %s" % (self.device, e)
            )

        self.vram_mb = (
            round((torch.cuda.memory_allocated(self.device) - before) / (1024 * 1024))
            if self.device.startswith("cuda")
            else None
        )
        self.loaded_at = time.time()
        self.last_used_at = None
        self.calls = 0
        # Lượt chạy đầu của CUDA (khởi tạo cuBLAS/kernel) chậm hơn hẳn — trả trước
        # lúc nạp thay vì bắt lượt tìm đầu tiên của người dùng chịu.
        self.encode_text(["warmup"])
        self.calls, self.last_used_at = 0, None

    def status(self) -> dict:
        """Ai đang giữ card nào, giữ bao nhiêu, đã dùng vào việc gì. Xem /health.

        Máy 8 card này dùng chung; một tiến trình giữ VRAM mà không nói được nó
        phục vụ gì thì người bên cạnh chỉ còn cách đoán.
        """
        return {
            "role": "search",
            "model": self.model_id,
            "device": self.device,
            "vram_held_mb": self.vram_mb,
            "resident_since": round(self.loaded_at),
            "calls": self.calls,
            "last_used_at": round(self.last_used_at) if self.last_used_at else None,
        }

    @on_gpu_thread
    def encode_text(self, texts: List[str]) -> np.ndarray:
        # padding="max_length" + max_length=64 là bắt buộc với SigLIP: model được
        # huấn luyện với độ dài cố định, dùng padding động sẽ ra vector khác.
        # lower(): SigLIP2 huấn luyện trên text viết thường — đo 2026-09-23 (120
        # câu, 8,6k frame) R@5 64,2 → 69,2 với câu đầy đủ, không đổi với câu gõ vội.
        batch = self.tokenizer(
            [t.lower() for t in texts], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(self.device)
        with self._torch.inference_mode():
            feats = self.model.get_text_features(**batch)
        self.calls += 1
        self.last_used_at = time.time()
        return l2_normalize(feats.float().cpu().numpy())

    @on_gpu_thread
    def encode_image(self, images: List) -> np.ndarray:
        from transformers import AutoImageProcessor

        if not hasattr(self, "_processor"):
            self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        # Phải ép CẢ dtype, không chỉ device: processor luôn trả pixel_values fp32
        # còn model nạp fp16, và conv2d đòi hai bên cùng kiểu. `encode_text` không
        # dính vì tokenizer trả số nguyên — embedding layer tự nâng kiểu.
        batch = self._processor(images=images, return_tensors="pt").to(
            self.device, getattr(self._torch, settings.MODEL_DTYPE)
        )
        with self._torch.inference_mode():
            feats = self.model.get_image_features(**batch)
        return l2_normalize(feats.float().cpu().numpy())


class SigLIP2Encoder(SigLIPEncoder):
    name = "siglip2"
    collection = "siglip2_frames"
    model_id = "google/siglip2-so400m-patch14-384"
