"""Tự dịch + trộn vector ở /search. Không nạp model, không chạm DB."""
import numpy as np
import pytest

from core import search as search_core
from core.models import translate
from core.retrieval import retrieve_per_query
from core.schemas import SearchRequest, Stage


class _Translator:
    def __init__(self, fail=False):
        self.batches = []
        self.fail = fail

    def translate_batch(self, texts):
        if self.fail:
            raise RuntimeError("het VRAM")
        self.batches.append(list(texts))
        return ["EN " + t for t in texts]


@pytest.fixture
def fake_translator(monkeypatch):
    monkeypatch.setattr(translate, "_cache", {})
    tr = _Translator()
    monkeypatch.setattr(translate, "get_translator", lambda: tr)
    return tr


def test_chi_dich_cau_co_dau(fake_translator):
    out = translate.auto_translations(["người áo đỏ", "nguoi ao do", "a red shirt"])
    assert out == {"người áo đỏ": "EN người áo đỏ"}


def test_dich_mot_lo_va_nho_cache(fake_translator):
    translate.auto_translations(["chó chạy", "mèo ngủ"])
    translate.auto_translations(["chó chạy"])
    assert fake_translator.batches == [["chó chạy", "mèo ngủ"]]


def test_dich_hong_thi_tra_rong_khong_nem_loi(monkeypatch):
    monkeypatch.setattr(translate, "_cache", {})
    monkeypatch.setattr(translate, "get_translator", lambda: _Translator(fail=True))
    assert translate.auto_translations(["chó chạy"]) == {}


class _Encoder:
    name = "stub"
    collection = "stub_frames"
    VEC = {"câu": [1.0, 0.0], "EN câu": [0.0, 1.0], "abc": [0.6, 0.8]}

    def __init__(self):
        self.calls = 0

    def encode_text(self, texts):
        self.calls += 1
        return np.array([self.VEC[t] for t in texts])


class _Milvus:
    def __init__(self):
        self.vectors = []

    def search(self, collection, vector, top_k, video_ids=None):
        self.vectors.append(np.asarray(vector).tolist())
        return []


def test_cau_co_ban_dich_la_tong_hai_vector_da_chuan_hoa():
    enc, mil = _Encoder(), _Milvus()
    retrieve_per_query(enc, mil, ["câu", "abc"], 10, translations={"câu": "EN câu"})
    s = 2 ** -0.5
    assert np.allclose(sorted(mil.vectors), sorted([[s, s], [0.6, 0.8]]))
    # Câu Việt và bản dịch encode chung MỘT lô, không thêm lượt gọi model.
    assert enc.calls == 1


def _solve(monkeypatch, **kw):
    seen = []

    def fake(texts):
        seen.append(texts)
        return {t: "EN " + t for t in texts}

    monkeypatch.setattr(search_core, "auto_translations", fake)
    monkeypatch.setattr(search_core, "search", lambda **_: [])

    class _Ctx:
        milvus = elastic = mongo = read_api = None

        def encoder(self):
            return None

    req = SearchRequest(stages=[Stage(queries=["chó", " "]), Stage(queries=["mèo"])], **kw)
    return search_core.solve(req, _Ctx()), seen


def test_solve_tra_ban_dich_cho_ui(monkeypatch):
    res, seen = _solve(monkeypatch)
    assert seen == [["chó", "mèo"]]
    assert res.translations == {"chó": "EN chó", "mèo": "EN mèo"}


def test_tat_auto_translate_thi_khong_dich(monkeypatch):
    res, seen = _solve(monkeypatch, auto_translate=False)
    assert seen == [] and res.translations == {}
