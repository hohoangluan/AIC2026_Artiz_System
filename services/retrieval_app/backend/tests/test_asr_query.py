import pytest

from core.stores.elastic import ElasticStore


def build(text):
    store = ElasticStore.__new__(ElasticStore)
    captured = {}
    store._ranked = lambda q, top_k, video_ids=None: captured.update(q=q) or []
    # Legacy DSL remains available for the historical CSAR benchmark.
    store._search_asr_current(text, 10)
    return captured["q"]["bool"]


def test_khong_co_must_va_moi_clause_la_constant_score():
    b = build("vùng đất an giang")
    assert set(b) == {"should"}
    assert all("constant_score" in c for c in b["should"])


def test_lap_tu_khong_tinh_them():
    boosts = [c["constant_score"]["boost"] for c in build("an giang an giang")["should"]]
    assert boosts.count(1000) == 2


@pytest.mark.parametrize("n", [1, 2, 3, 6, 10, 15])
def test_diem_thu_tu_va_lap_khong_vuot_bac_tren(n):
    should = build(" ".join("tu%d" % i for i in range(n)))["should"]
    boosts = [c["constant_score"]["boost"] for c in should]
    rest = [b for b in boosts if b not in (10000, 8000, 1000)]
    repeat = [b for b in rest if b < 6]
    order = [b for b in rest if b >= 6]
    assert sum(order) <= 900 + 1e-6
    assert sum(repeat) <= 7 + 1e-6
    assert not order or min(order) > sum(repeat)
    assert boosts.count(1000) == min(n, 10)
