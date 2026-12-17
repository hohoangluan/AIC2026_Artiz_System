from core.stores.elastic import ElasticStore


def build(text):
    store = ElasticStore.__new__(ElasticStore)
    captured = {}
    store._ranked = lambda q, top_k, video_ids=None: captured.update(q=q) or []
    store.search_ocr(text, 10)
    return captured["q"]["bool"]


def exact_clauses(b):
    return [c for c in b["should"] if "ocr_text.exact" in str(c)]


def test_cau_co_dau_them_clause_giu_dau_voi_nguyen_van():
    b = build("cà chua")
    exact = exact_clauses(b)
    assert [c["constant_score"]["boost"] for c in exact] == [250, 100]
    assert "cà chua" in str(exact)
    assert "cà" not in str(b["must"])


def test_cau_khong_dau_khong_them_clause_giu_dau():
    assert exact_clauses(build("ca chua")) == []


def test_dau_chi_pha_hoa_khong_lat_tang_phrase():
    boosts = {c["constant_score"]["boost"] for c in build("cà chua")["should"]}
    assert 250 + 100 < 500 and {500, 250, 100} <= boosts
