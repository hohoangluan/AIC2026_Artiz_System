"""Encoder câu tìm -> vector caption (bge-m3, Vietnamese_Embedding). Chỉ mã hoá text: không có vector ảnh."""
import os
from typing import List

import numpy as np

from config import settings
from core.models.base import Encoder, l2_normalize, on_gpu_thread


class TextEmbedEncoder(Encoder):
    def __init__(self, name: str, model_id: str, collection: str):
        os.environ.setdefault("HF_HOME", settings.HF_HOME)
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.name, self.model_id, self.collection, self.dim = name, model_id, collection, 1024
        self._torch = torch
        self.device = settings.pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(self.device).eval()

    @on_gpu_thread
    def encode_text(self, texts: List[str]) -> np.ndarray:
        # Cùng cách mã hoá lúc dựng index (scripts/caption_embed.py): vector token [CLS], max_length 512.
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            return l2_normalize(self.model(**batch).last_hidden_state[:, 0].float().cpu().numpy())

    def encode_image(self, images: List) -> np.ndarray:
        raise NotImplementedError("vector caption chỉ tìm bằng câu chữ")
