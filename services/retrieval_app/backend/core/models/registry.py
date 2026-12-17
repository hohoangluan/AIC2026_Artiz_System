"""Sổ đăng ký model. Đây là chỗ DUY NHẤT ánh xạ tên model sang class."""
from typing import Callable, Dict

from core.models.base import Encoder

# Model được nạp lười (lazy) vì mỗi cái tốn vài GB VRAM; chỉ nạp khi thực sự dùng.
_FACTORIES: Dict[str, Callable[[], Encoder]] = {}
_INSTANCES: Dict[str, Encoder] = {}


def register(name: str, factory: Callable[[], Encoder]) -> None:
    _FACTORIES[name] = factory


def get_encoder(name: str) -> Encoder:
    if name not in _INSTANCES:
        if name not in _FACTORIES:
            raise KeyError(
                "Model %r chua dang ky. Da co: %s" % (name, sorted(_FACTORIES))
            )
        _INSTANCES[name] = _FACTORIES[name]()
    return _INSTANCES[name]


def loaded(name: str):
    """Instance đã nạp, hoặc None. KHÔNG nạp mới — dùng cho /health."""
    return _INSTANCES.get(name)


def available() -> list:
    return sorted(_FACTORIES)


def _siglip2() -> Encoder:
    from core.models.siglip import SigLIP2Encoder

    return SigLIP2Encoder()


register("siglip2", _siglip2)


def _caption_encoder(name: str, model_id: str) -> Callable[[], Encoder]:
    def factory() -> Encoder:
        from core.models.textembed import TextEmbedEncoder

        return TextEmbedEncoder(name, model_id, "caption_%s" % name)

    return factory


register("bge", _caption_encoder("bge", "BAAI/bge-m3"))
register("viemb", _caption_encoder("viemb", "AITeamVN/Vietnamese_Embedding"))
