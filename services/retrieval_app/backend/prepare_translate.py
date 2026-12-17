"""Đổi envit5 sang định dạng CTranslate2 float32 cho core/models/translate.py: PYTHONPATH=. python prepare_translate.py"""
import os

from config import settings

os.environ.setdefault("HF_HOME", settings.HF_HOME)
from ctranslate2.converters import TransformersConverter
from transformers import T5ForConditionalGeneration

# ctranslate2 4.9 truyền `dtype`, transformers 4.51 (bản bắt buộc của SigLIP2) chỉ biết `torch_dtype`.
_load = T5ForConditionalGeneration.from_pretrained
T5ForConditionalGeneration.from_pretrained = lambda *a, dtype=None, **k: _load(*a, torch_dtype=dtype, **k)
TransformersConverter(settings.TRANSLATE_MODEL_ID).convert(settings.TRANSLATE_CT2_DIR)
