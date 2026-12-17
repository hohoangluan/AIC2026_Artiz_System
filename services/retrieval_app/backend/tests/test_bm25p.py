"""Numerical checks against He et al. (2011), not live quality benchmarks."""
import math

import pytest


def test_nc_counts_windows_once_and_keeps_overlaps():
    from core.asr_ranking import nc_frequency
    assert nc_frequency([0], [2], 4, 3) == 1
    assert nc_frequency([0, 2], [1, 3], 4, 3) == 2
    assert nc_frequency([0, 2], [1, 3], 4, 8) == 0
    assert nc_frequency([0], [3], 4, 3) == 0
    assert nc_frequency([2], [0], 4, 3) == 1


def test_paper_equations_numeric_query_frequency_and_mean_pair_weight():
    from core.asr_ranking import BM25PConfig, score_documents
    docs = {0: {"a": [0, 2], "b": [1]}, 1: {"a": [0]}}
    docs.update({i: {"x": [0]} for i in range(2, 8)})
    lengths = {0: 3, **{i: 1 for i in range(1, 8)}}
    mult = {i: 1 for i in docs}
    cfg = BM25PConfig(window=3)
    got = score_documents(["a", "a", "b"], docs, lengths, mult, cfg)[0]
    q_a = 1001 * 2 / 1002
    k_uni = 1.2 * (.25 + .75 * 3 / (10 / 8))
    k_bi = 1.2 * (.25 + .75 * 2 / (2 / 8))
    expected = (
        math.log(6.5 / 2.5) * 2.2 * 2 / (k_uni + 2) * q_a
        + math.log(7.5 / 1.5) * 2.2 / (k_uni + 1)
        + math.log(7.5 / 1.5) * 2.2 / (k_bi + 1) * (q_a + 1) / 2
    )
    assert got == pytest.approx(expected)


def test_negative_idf_and_multiplicity_are_preserved():
    from core.asr_ranking import BM25PConfig, score_documents
    scores = score_documents(["a"], {0: {"a": [0]}, 1: {"x": [0]}},
                             {0: 1, 1: 1}, {0: 4, 1: 1}, BM25PConfig())
    assert scores == {0: pytest.approx(math.log(1.5 / 4.5))}


def test_all_distinct_query_pairs_and_unigram_ablation():
    from core.asr_ranking import BM25PConfig, score_documents
    docs = {0: {"a": [0], "b": [2], "c": [1]}, **{i: {"x": [0]} for i in range(1, 9)}}
    lengths = {0: 3, **{i: 1 for i in range(1, 9)}}
    mult = {i: 1 for i in docs}
    def score(q, alpha2):
        return score_documents(q, docs, lengths, mult, BM25PConfig(window=3, alpha2=alpha2))[0]
    assert score(["a", "b", "c"], 1) == pytest.approx(score(["c", "b", "a"], 1))
    unigram = score(["a", "b", "c"], 0)
    pair_bonus = score(["a", "b"], 1) - score(["a", "b"], 0)
    assert score(["a", "b", "c"], 1) - unigram == pytest.approx(3 * pair_bonus)


def test_invalid_parameters_rejected():
    from core.asr_ranking import BM25PConfig
    for kwargs in ({"window": 1}, {"b1": -1}, {"k1": 0}, {"alpha2": float("nan")}):
        with pytest.raises(ValueError):
            BM25PConfig(**kwargs)


def test_snapshot_full_statistics_scope_and_duplicate_frames(tmp_path):
    from core.asr_ranking import BM25PConfig
    from core.stores.asr_corpus import AsrCorpus
    path = tmp_path / "asr.sqlite"
    records = [("V1", 2, [("a", 0), ("b", 1)]), ("V1", 1, [("a", 0), ("b", 1)]),
               ("V2", 8, [("a", 0)])] + [("X", i, [("x", 0)]) for i in range(8)]
    AsrCorpus.build(path, records, {"index_fingerprint": "live"})
    corpus = AsrCorpus(path, expected_fingerprint="live")
    cfg = BM25PConfig(window=2)
    all_hits = corpus.search(["a", "b"], 20, config=cfg)
    scoped = corpus.search(["a", "b"], 20, ["V1"], cfg)
    assert scoped == [h for h in all_hits if h[0].startswith("V1:")]
    assert scoped[0][0] == "V1:1"  # Numeric frame tie-break, not insertion order.
    assert scoped[0][1] == scoped[1][1]
    assert corpus.manifest["document_count"] == 11
    assert corpus.manifest["unique_texts"] == 3
    assert corpus.search(["missing"], 10) == []


def test_snapshot_rejects_missing_and_stale_artifacts(tmp_path):
    from core.errors import RetrievalUnavailable
    from core.stores.asr_corpus import AsrCorpus
    path = tmp_path / "asr.sqlite"
    with pytest.raises(RetrievalUnavailable, match="prepare_asr_corpus"):
        AsrCorpus(path)
    AsrCorpus.build(path, [("V", 0, [("a", 0)])], {"index_fingerprint": "old"})
    with pytest.raises(RetrievalUnavailable, match="stale"):
        AsrCorpus(path, expected_fingerprint="new")


def test_snapshot_scores_all_candidates_before_cutoff(tmp_path):
    from core.asr_ranking import BM25PConfig
    from core.stores.asr_corpus import AsrCorpus
    path = tmp_path / "asr.sqlite"
    # A long rare-word document with many close occurrences beats a shorter
    # document under a sufficiently strong proximity weight. Neither is cut.
    records = [("SHORT", 1, [("a", 0), ("b", 5)]),
               ("PROX", 1, [("a", 0), ("b", 1), ("z", 10)])]
    records += [("X", i, [("x", 0)]) for i in range(9)]
    AsrCorpus.build(path, records, {})
    corpus = AsrCorpus(path)
    assert corpus.search(["a", "b"], 1, config=BM25PConfig(window=2, alpha2=0))[0][0] == "SHORT:1"
    config = BM25PConfig(window=2, alpha2=10)
    assert corpus.search(["a", "b"], 1, config=config)[0][0] == "PROX:1"


def test_elastic_bm25_without_fuzzy_dispatch_and_legacy_csar(monkeypatch):
    from core.stores.elastic import ElasticStore
    store = object.__new__(ElasticStore)
    captured = []
    store._ranked = lambda q, k, vs=None: captured.append((q, k, vs)) or ["V:1"]
    assert store.search_asr("cá bột", 5, ["V"], mode="bm25") == ["V:1"]
    q, k, vs = captured[-1]
    assert q["match"]["transcript"] == {
        "query": "cá bột", "operator": "or",
    }
    assert (k, vs) == (5, ["V"])
    store._ranked_scored = lambda q, k, vs=None: captured.append((q, k, vs)) or [("V:1", 2.0)]
    assert store.search_asr_scored("cá bột", 5, ["V"], mode="bm25") == [("V:1", 2.0)]
    assert captured[-1] == (q, 5, ["V"])
    store._search_asr_current("cá bột", 5)
    assert "should" in captured[-1][0]["bool"]
    with pytest.raises(ValueError, match="mode"):
        store.search_asr("cá bột", 5, mode="oops")
    assert store.search_asr("  ", 5, mode="bm25p") == []


def test_elastic_snapshot_uses_real_analyzed_query_and_scope(monkeypatch):
    from core.stores.elastic import ElasticStore
    store = object.__new__(ElasticStore)
    class Indices:
        def analyze(self, **kwargs):
            assert kwargs["field"] == "transcript"
            return {"tokens": [{"token": "cá"}, {"token": "bột"}]}
    class Client:
        indices = Indices()
    class Corpus:
        def search(self, tokens, top_k, video_ids, config):
            assert tokens == ["cá", "bột"]
            assert video_ids == ["V"]
            return [("V:2", 4.0)]
    store.client, store.index = Client(), "frame_text"
    monkeypatch.setattr(store, "_asr_corpus", lambda: Corpus())
    assert store.search_asr("CÁ BỘT", 5, ["V"], mode="bm25p") == ["V:2"]
    assert store.search_asr_scored("CÁ BỘT", 5, ["V"], mode="bm25p") == [("V:2", 4.0)]


def test_elastic_prepare_snapshot_deduplicates_only_storage(tmp_path, monkeypatch):
    from core.stores.elastic import ElasticStore
    from core.stores.asr_corpus import AsrCorpus
    store = object.__new__(ElasticStore)
    calls = []
    class Client:
        page = 0
        def open_point_in_time(self, **kwargs):
            return {"id": "pit"}
        def close_point_in_time(self, **kwargs):
            calls.append("closed")
        def search(self, **kwargs):
            self.page += 1
            if self.page > 1:
                return {"hits": {"hits": []}}
            return {"hits": {"hits": [
                {"_id": str(i), "sort": [i], "_source": {"video_id": "V", "frame_idx": i, "transcript": "a b"}}
                for i in (1, 2)
            ]}}
        def mtermvectors(self, *, index, docs, fields, positions, offsets,
                         payloads, term_statistics, field_statistics):
            assert len(docs) == 1
            assert fields == ["transcript"] and positions
            calls.append("vectors")
            return {"docs": [{"found": True, "term_vectors": {"transcript": {"terms": {
                "a": {"tokens": [{"position": 0}]}, "b": {"tokens": [{"position": 1}]},
            }}}}]}
    store.client, store.index = Client(), "frame_text"
    monkeypatch.setattr(store, "asr_index_manifest", lambda: {"index_fingerprint": "fixed", "document_count": 2})
    path = tmp_path / "snapshot.sqlite"
    manifest = store.prepare_asr_corpus(path)
    assert manifest["document_count"] == 2
    assert manifest["unique_texts"] == 1
    assert calls == ["closed", "vectors"]
    corpus = AsrCorpus(path, "fixed")
    assert [key for key, _ in corpus.search(["a"], 5)] == ["V:1", "V:2"]


def test_reader_never_mixes_old_statistics_with_replaced_postings(tmp_path):
    from core.errors import RetrievalUnavailable
    from core.stores.asr_corpus import AsrCorpus
    path = tmp_path / "asr.sqlite"
    AsrCorpus.build(path, [("A", 0, [("a", 0)])], {})
    old_reader = AsrCorpus(path)
    AsrCorpus.build(path, [("B", 0, [("b", 0)]), ("C", 0, [("b", 0)])], {})
    with pytest.raises(RetrievalUnavailable, match="replaced"):
        old_reader.search(["b"], 10)
