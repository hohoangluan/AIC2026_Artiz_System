"""Dịch Việt→Anh tại chỗ — DỰ PHÒNG cho `/rewrite` khi Gemini không trả lời.

Vì sao cần: endpoint Gemini có những đợt vài phút treo 26-30s mỗi request (đo
2026-08-12, xem AGENTS.md §4). Rewrite không nằm trong đường tìm kiếm nên hệ
thống không sập, nhưng người dùng mất một cú bấm giữa lúc thi. Model này chạy
trên GPU của chính máy này nên không phụ thuộc mạng.

Chất lượng THUA Gemini rõ, đây không phải hàng thay thế (đo 2026-08-12, cùng bộ
câu): "người dẫn chương trình mặc vest đen" → "The man in the suit" (mất "dẫn
chương trình", mất "đen"); "cận cảnh bàn tay cầm ly nước" → "close - up of the
hand holding the glass" (mất "nước"). Và nó **vỡ hẳn khi gõ không dấu** ("mot
nguoi dang chay tren duong" → "a vegan on the street") trong khi Gemini dịch
đúng. Vì thế Gemini vẫn là đường chính, cái này chỉ đỡ khi Gemini im.
"""
import os
import time
from typing import Optional

from config import settings


class Translator:
    def __init__(self, device: str = None):
        os.environ.setdefault("HF_HOME", settings.HF_HOME)
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._torch = torch
        self.model_id = settings.TRANSLATE_MODEL_ID
        self.device = device or settings.pick_translate_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        # fp32 chứ không MODEL_DTYPE như SigLIP: envit5 là T5, mà T5 fp16 tràn số
        # thành NaN/inf ở lớp attention — bản dịch ra rác chứ không báo lỗi. 1 GB
        # fp32 vẫn rẻ hơn nhiều so với việc đi dò một bug im lặng.
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id)
        before = torch.cuda.memory_allocated(self.device) if self.device.startswith("cuda") else 0
        try:
            self.model = model.to(self.device).eval()
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise settings.GpuUnavailableError(
                "Het VRAM tren %s giua luc nap model dich: %s" % (self.device, e)
            )

        self.vram_mb = (
            round((torch.cuda.memory_allocated(self.device) - before) / (1024 * 1024))
            if self.device.startswith("cuda")
            else None
        )
        self.loaded_at = time.time()
        self.last_used_at = None
        self.calls = 0

    def status(self) -> dict:
        return {
            "role": "translate",
            "model": self.model_id,
            "device": self.device,
            "vram_held_mb": self.vram_mb,
            "resident_since": round(self.loaded_at),
            "calls": self.calls,
            "last_used_at": round(self.last_used_at) if self.last_used_at else None,
        }

    def translate(self, text: str) -> str:
        # envit5 nhận "vi: <câu>" và trả "en: <câu>" — tiền tố là cách nó biết
        # hướng dịch, không phải rác nên đừng bỏ ở đầu vào.
        batch = self.tokenizer(["vi: " + text], return_tensors="pt", padding=True).to(self.device)
        with self._torch.inference_mode():
            out = self.model.generate(**batch, max_new_tokens=64, num_beams=1)
        self.calls += 1
        self.last_used_at = time.time()
        got = self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        return got[3:].strip() if got.startswith("en:") else got


_instance: Optional[Translator] = None


def get_translator() -> Translator:
    """Singleton, nạp lười. Ném GpuUnavailableError khi không còn VRAM."""
    global _instance
    if _instance is None:
        _instance = Translator()
    return _instance


def loaded() -> Optional[Translator]:
    """Instance đã nạp, hoặc None. KHÔNG nạp mới — dùng cho /health."""
    return _instance


def translate_or_none(text: str) -> Optional[str]:
    """Bản dịch, hoặc None nếu không dịch được vì bất cứ lý do gì.

    Nuốt mọi lỗi giống `GeminiClient.generate`: đây là đường dự phòng, nó hỏng
    thì người dùng quay lại đúng trạng thái cũ (rewrite trả rỗng), không được
    làm hỏng thêm cái gì.
    """
    try:
        return get_translator().translate(text) or None
    except Exception as e:
        print("[translate] dich that bai: %s: %s" % (type(e).__name__, e))
        return None
