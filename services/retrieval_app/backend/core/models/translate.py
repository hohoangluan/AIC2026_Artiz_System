"""Dịch Việt→Anh tại chỗ — ĐƯỜNG CHÍNH cho `/rewrite`.

Trước đây là dự phòng khi Gemini treo. Giờ dùng luôn: nhanh hơn (~0,34s vs
0,7–1,2s Gemini), không phụ thuộc mạng, không tốn quota. Chất lượng THUA Gemini
rõ (đo 2026-08-12): mất chi tiết ở câu dài, vỡ hẳn khi gõ không dấu. Nhưng đủ
dùng cho SigLIP.

Từ 2026-09-23 còn là đường TỰ ĐỘNG của /search (`auto_translations`): mỗi câu
có dấu được dịch rồi cộng vector với chính câu tiếng Việt — xem
core/retrieval.py::retrieve_per_query.
"""
import os
import re
import time
from typing import Dict, List, Optional

from config import settings


_LABEL = re.compile(r"^(en:\s*)?((image|picture|photo|video)\s*:\s*)?", re.I)


class Translator:
    def __init__(self, device: str = None):
        os.environ.setdefault("HF_HOME", settings.HF_HOME)
        # torch PHẢI import trước ctranslate2: nó nạp sẵn cuBLAS/cuDNN mà ctranslate2 cần.
        import torch
        import ctranslate2
        from transformers import AutoTokenizer

        self.model_id = settings.TRANSLATE_MODEL_ID
        self.device = device or settings.pick_translate_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        # CTranslate2 thay generate() của HF: vòng sinh từng token của HF là Python giữ GIL
        # ~0,67s/câu dài nên nhiều người tìm cùng lúc phải xếp hàng; bản C++ ~0,1s và nhả GIL.
        # Đo 2026-12-17 trên 180 câu: float32 ra bản dịch giống HF 180/180, int8 chỉ 95, fp16 176.
        free = torch.cuda.mem_get_info(self.device)[0]
        try:
            self.model = ctranslate2.Translator(settings.TRANSLATE_CT2_DIR, device="cuda",
                                                device_index=torch.device(self.device).index, compute_type="float32")
        except RuntimeError as e:
            raise settings.GpuUnavailableError("Khong nap duoc model dich len %s: %s" % (self.device, e))
        self.vram_mb = round((free - torch.cuda.mem_get_info(self.device)[0]) / (1024 * 1024))
        self.loaded_at = time.time()
        self.last_used_at = None
        self.calls = 0
        # Lượt generate đầu tiên chậm ~1s (khởi tạo CUDA/kernel) — trả trước lúc
        # nạp thay vì bắt lượt /search đầu tiên chịu.
        self.translate_batch(["một người đang đi trên đường"])
        self.calls, self.last_used_at = 0, None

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
        return self.translate_batch([text])[0]

    def translate_batch(self, texts: List[str]) -> List[str]:
        # envit5 nhận "vi: <câu>" và trả "en: <câu>" — tiền tố là cách nó biết
        # hướng dịch, không phải rác nên đừng bỏ ở đầu vào.
        # "Hình ảnh: " cho câu cụt ngữ cảnh ảnh: không có nó envit5 chọn nghĩa
        # kiểu báo chí — "áo đen" → "black", "con mực trong tô" → "ink in bowl".
        # Model đáp lại bằng nhãn "Image:/Picture:/Video:" nên phải bóc (_LABEL).
        tok = self.tokenizer
        batch = [tok.convert_ids_to_tokens(ids) for ids in tok(["vi: Hình ảnh: " + t for t in texts])["input_ids"]]
        out = self.model.translate_batch(batch, beam_size=1, max_decoding_length=64)
        self.calls += 1
        self.last_used_at = time.time()
        return [_LABEL.sub("", tok.decode(tok.convert_tokens_to_ids(r.hypotheses[0]), skip_special_tokens=True).strip())
                for r in out]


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


# Chỉ dịch câu CÓ DẤU: envit5 dịch câu không dấu ra rác ("mot nguoi dang chay"
# → "a vegan on the street"), đo 2026-09-23 trộn bản dịch đó vào kéo R@10 từ
# 36,7% xuống 2,5%. Câu tiếng Anh (đã bấm ✨) cũng không có dấu nên tự bị bỏ qua.
_VI_MARKS = re.compile("[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.I)
_cache: Dict[str, str] = {}


def auto_translations(texts: List[str]) -> Dict[str, str]:
    """{câu có dấu: bản dịch} cho /search. Dịch hỏng thì thiếu khoá, không ném lỗi:
    tìm kiếm vẫn chạy bằng riêng câu tiếng Việt như trước khi có tính năng này.

    Cache trong tiến trình vì người dùng tìm lại cùng câu rất thường xuyên (sửa
    filter, Load more), mỗi lần dịch tốn ~0,3s.
    """
    todo = sorted({t for t in texts if t not in _cache and _VI_MARKS.search(t)})
    if todo:
        try:
            _cache.update(zip(todo, get_translator().translate_batch(todo)))
        except Exception as e:
            print("[translate] dich tu dong that bai: %s: %s" % (type(e).__name__, e))
    return {t: _cache[t] for t in texts if _cache.get(t)}
