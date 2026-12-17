from core.csar_ranking import coherent_order, exact_phrase, rank_key, score_number
from core.stores.asr_corpus import AsrCorpus
from core.stores.elastic import ElasticStore


def test_one_ordered_chain_beats_independent_pair_matches():
    query = ["a", "b", "c"]
    split = {"a": [0], "b": [1, 100], "c": [101]}
    whole = {"a": [0], "b": [1], "c": [2]}
    assert coherent_order(query, split, 40)[0] == 2
    assert coherent_order(query, whole, 40) == (3, 2, 0)
    assert rank_key(query, whole) < rank_key(query, split)


def test_coverage_is_absolute_and_numeric_score_preserves_tuple_order():
    query = ["a", "b", "c", "d"]
    four_spread = {"a": [0], "b": [100], "c": [200], "d": [300]}
    three_compact = {"a": [0], "b": [1], "c": [2]}
    assert rank_key(query, four_spread) < rank_key(query, three_compact)
    assert score_number(query, four_spread) > score_number(query, three_compact)
    assert exact_phrase(query, four_spread) is False


def test_frame_search_scores_full_coverage_bucket_before_limit_and_honors_video_scope(tmp_path):
    path = tmp_path / "asr.sqlite"
    records = [
        ("SPLIT", 7, [("a", 0), ("b", 1), ("b", 100), ("c", 101)]),
        ("WIN", 20, [("a", 0), ("b", 1), ("c", 2)]),
        ("WIN", 3, [("a", 0), ("b", 1), ("c", 2)]),
        ("PART", 1, [("a", 0), ("b", 1)]),
    ]
    AsrCorpus.build(path, records, {"index_fingerprint": "same"})
    corpus = AsrCorpus(path, expected_fingerprint="same")
    assert [key for key, _ in corpus.search_csar(["a", "b", "c"], 2)] == ["WIN:3", "WIN:20"]
    assert [key for key, _ in corpus.search_csar(["a", "b", "c"], 2, ["SPLIT", "PART"])] == ["SPLIT:7", "PART:1"]


def test_current_dispatch_uses_snapshot_and_scored_api_matches_rank_order(monkeypatch):
    store = object.__new__(ElasticStore)
    class Indices:
        def analyze(self, **kwargs):
            return {"tokens": [{"token": "cá"}, {"token": "bột"}]}
    class Client:
        indices = Indices()
    class Corpus:
        def search_csar(self, tokens, top_k, video_ids=None):
            assert (tokens, top_k, video_ids) == (["cá", "bột"], 2, ["V"])
            return [("V:2", 321), ("V:9", 300)]
    store.client, store.index = Client(), "frame_text"
    monkeypatch.setattr(store, "_asr_corpus", lambda: Corpus())
    assert store.search_asr("CÁ BỘT", 2, ["V"]) == ["V:2", "V:9"]
    assert store.search_asr_scored("CÁ BỘT", 2, ["V"]) == [("V:2", 321), ("V:9", 300)]
