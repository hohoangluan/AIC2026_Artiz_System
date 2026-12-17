import pytest

from benchmark_asr import quality_metrics, validate_query, run_benchmark


def test_quality_rank_two_and_unlabelled_vs_known_empty():
    keys = ['V:1', 'V:2']
    score = quality_metrics(keys, {'qid': 'q', 'asr': 'x', 'relevant_frames': ['V:2']})
    assert score == {'R@1': 0.0, 'R@5': 1.0, 'R@20': 1.0, 'R@50': 1.0, 'R@100': 1.0, 'mean_recall': .8, 'MRR': .5}
    assert quality_metrics(keys, {'qid': 'q', 'asr': 'x'}) is None
    assert quality_metrics(keys, {'qid': 'q', 'asr': 'x', 'relevant_frames': []})['MRR'] == 0


def test_frame_objects_and_inclusive_intervals():
    query = validate_query({'qid': 'q', 'asr': 'x', 'relevant_frames': [{'video_id': 'V', 'frame_idx': 2}], 'relevant_intervals': [{'video_id': 'X', 'start_frame': 3, 'end_frame': 5}]})
    assert quality_metrics(['X:5'], query)['R@1'] == 1
    assert quality_metrics(['X:6', 'V:2'], query)['MRR'] == .5


@pytest.mark.parametrize('query', [
    {'qid': 'q', 'asr': 'x', 'relevant_intervals': [{'video_id': 'V', 'start_frame': 5, 'end_frame': 3}]},
    {'qid': 'q', 'asr': 'x', 'video_ids': 'V'},
    {'qid': 'q', 'asr': 'x', 'relevant_frames': ['V:no']},
    {'qid': 'q', 'asr': 'x', 'relevant_frame': ['V:2']},
])
def test_invalid_input(query):
    with pytest.raises(ValueError):
        validate_query(query)


class Store:
    def __init__(self):
        self.calls = []

    def asr_index_manifest(self):
        return {'fingerprint': 'abc', 'count': 2, 'settings': {'shards': 1}}

    def bm25p_config(self):
        from core.asr_ranking import BM25PConfig
        return BM25PConfig()

    def _asr_corpus(self):
        return type('Corpus', (), {'manifest': {'corpus_hash': 'def'}})()

    def search_asr_scored(self, text, top_k, video_ids=None, mode='current', config=None):
        self.calls.append((mode, config))
        if mode == 'bm25':
            raise RuntimeError('offline')
        return [('V:1', -2.0), ('V:2', 0.0)]


def test_benchmark_reproducibility_ablation_errors_and_raw_runs():
    store = Store()
    query = {'qid': 'q', 'asr': 'x', 'relevant_frames': ['V:2']}
    result = run_benchmark(store, [query], seed=7, warmups=1, repeats=2)
    assert len(store.calls) == 12
    assert len(result['runs']) == 8
    assert result['manifest']['index']['fingerprint'] == 'abc'
    assert result['manifest']['snapshot']['corpus_hash'] == 'def'
    assert result['summary']['bm25']['error_count'] == 2
    assert result['summary']['bm25']['quality'] is None
    assert result['summary']['current']['quality']['MRR'] == .5
    assert result['summary']['current']['p95_ms'] >= result['summary']['current']['p50_ms']
    successful = [r for r in result['runs'] if r['error'] is None]
    assert successful[0]['ranking'][0]['score'] == -2
    assert any(config and config.alpha2 == 0 for _, config in store.calls)
    second = run_benchmark(Store(), [query], seed=7, warmups=1, repeats=2)
    assert [(r['qid'], r['method']) for r in result['runs']] == [(r['qid'], r['method']) for r in second['runs']]


def test_metadata_failure_is_recorded_and_does_not_hide_runs():
    class BrokenMetadata(Store):
        def asr_index_manifest(self):
            raise RuntimeError('metadata unavailable')
    result = run_benchmark(BrokenMetadata(), [{'qid': 'q', 'asr': 'x'}], warmups=0, repeats=1)
    assert result['manifest']['index'] is None
    assert result['manifest']['index_error']['message'] == 'metadata unavailable'
    assert len(result['runs']) == 4
    assert result['summary']['current']['quality'] is None
