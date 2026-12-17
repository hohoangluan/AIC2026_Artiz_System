"""`siglip` (SigLIP gốc) không còn đăng ký — chỉ siglip2 là retriever thật của
repo (config/models.yaml: search.retriever: siglip2). SigLIPEncoder vẫn tồn
tại trong core/models/siglip.py làm base class của SigLIP2Encoder, chỉ không
tự đăng ký riêng nữa."""
import pytest

from core.models.registry import available, get_encoder


def test_siglip2_va_hai_encoder_caption_duoc_dang_ky():
    assert available() == ["bge", "siglip2", "viemb"]


def test_siglip_goc_khong_con_load_duoc():
    with pytest.raises(KeyError):
        get_encoder("siglip")
