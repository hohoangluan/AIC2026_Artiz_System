from collections import Counter
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from core import search, search_compare
from core.errors import RetrievalUnavailable
from core.schemas import Filters, FrameRef, SearchRequest, Stage


class Elastic:
    def __init__(self):
        self.calls = Counter()
        self.fail = None

    def search_asr(self, text, top_k, video_ids=None, mode='current'):
        self.calls[mode] += 1
        if self.fail == mode:
            raise RuntimeError('ASR unavailable')
        offset = 10 if text == 'later' else 0
        return ['V:%d' % (i + offset) for i in {'current': [1, 2], 'bm25': [2, 1], 'bm25p': [3, 1]}[mode]]

    def search_ocr(self, *args):
        self.calls['ocr'] += 1
        return ['V:1']

    def search_objects(self, *args):
        self.calls['obj'] += 1
        return ['V:1', 'V:2', 'V:3']


def context():
    elastic = Elastic()
    encoder = SimpleNamespace(collection='test', encode_text=lambda texts: texts)
    counts = Counter()
    def vector(*args):
        counts['vector'] += 1
        return [(FrameRef(video_id='V', frame_idx=1), .9)]
    def near(*args):
        counts['near'] += 1
        return [[(FrameRef(video_id='V', frame_idx=1), 1.)]]
    return SimpleNamespace(elastic=elastic, encoder=lambda: encoder,
                           milvus=SimpleNamespace(search=vector, near_duplicates=near),
                           read_api=None, mongo=None, counts=counts)


def request(**kwargs):
    return SearchRequest(stages=[Stage(filters=Filters(asr='speech'))], auto_translate=False, **kwargs)


def indices(result):
    return [chain.frames[0].frame_idx for chain in result.chains]


def test_compare_independent_rankings_totals_limits_and_timings():
    ctx = context()
    result = search_compare.solve(request(limit=1), ctx)
    assert {mode: indices(value) for mode, value in result.results.items()} == {'current': [1], 'bm25': [2], 'bm25p': [3]}
    for value in result.results.values():
        assert value.total == 2
        assert set(value.timings) == {'asr_ms', 'postprocess_ms'}
        assert all(t >= 0 for t in value.timings.values())
    assert result.shared_ms >= 0
    assert result.comparison_elapsed_ms >= 0
    assert ctx.elastic.calls == Counter(current=1, bm25=1, bm25p=1)


def test_shared_branches_translation_objects_and_exclusions_once(monkeypatch):
    ctx = context()
    translations = []
    monkeypatch.setattr(search, 'auto_translations', lambda texts: translations.append(texts) or {})
    req = SearchRequest(stages=[Stage(queries=['scene'], filters=Filters(asr='speech', ocr='letters', objects=['person']))], exclude_refs=[FrameRef(video_id='V', frame_idx=1)])
    result = search_compare.solve(req, ctx)
    assert translations == [['scene']]
    assert ctx.counts == Counter(vector=1, near=1)
    assert ctx.elastic.calls == Counter(current=1, bm25=1, bm25p=1, ocr=1, obj=1)
    assert result.exclusions[0].hidden == 1
    assert all(1 not in indices(v) for v in result.results.values())


def test_multistage_preserves_stage_order_and_aligns_each_mode():
    ctx = context()
    req = SearchRequest(stages=[Stage(filters=Filters(asr='speech')), Stage(filters=Filters(asr='later'))], auto_translate=False, min_gap=1)
    result = search_compare.solve(req, ctx)
    for value in result.results.values():
        assert value.chains
        assert all(c.frames[0].frame_idx < c.frames[1].frame_idx for c in value.chains)
    assert ctx.elastic.calls == Counter(current=2, bm25=2, bm25p=2)


def test_default_dispatch_supports_old_elastic_signature():
    ctx = context()
    ctx.elastic.search_asr = lambda text, top_k, video_ids=None: ['V:9']
    assert indices(search.solve(request(), ctx)) == [9]


def test_single_mode_dispatch():
    ctx = context()
    assert indices(search.solve(request(asr_mode='bm25p'), ctx)) == [3, 1]
    assert ctx.elastic.calls == Counter(bm25p=1)


def test_invalid_mode_is_rejected():
    with pytest.raises(ValidationError):
        request(asr_mode='unknown')


def test_blank_asr_is_client_error_before_resources():
    with pytest.raises(ValueError):
        search_compare.solve(SearchRequest(stages=[Stage(queries=['scene'])]), None)


def test_asr_failure_never_returns_partial_compare():
    ctx = context()
    ctx.elastic.fail = 'bm25p'
    with pytest.raises(RetrievalUnavailable):
        search_compare.solve(request(), ctx)


def test_shared_failure_never_returns_partial_compare():
    ctx = context()
    ctx.elastic.search_ocr = lambda *args: (_ for _ in ()).throw(RuntimeError('OCR down'))
    req = request()
    req.stages[0].filters.ocr = 'letters'
    with pytest.raises(RetrievalUnavailable):
        search_compare.solve(req, ctx)


def test_unreadable_image_keeps_client_error_before_asr(monkeypatch):
    from core import video
    ctx = context()
    monkeypatch.setattr(video, 'get_jpeg', lambda *args: None)
    req = request()
    req.stages[0].image_refs = [FrameRef(video_id='V', frame_idx=99)]
    with pytest.raises(ValueError):
        search_compare.solve(req, ctx)
    assert not ctx.elastic.calls


def test_stage_without_asr_reuses_its_ranking_for_each_column():
    ctx = context()
    req = SearchRequest(stages=[Stage(filters=Filters(asr='speech')), Stage(filters=Filters(ocr='later'))], auto_translate=False, min_gap=0)
    ctx.elastic.search_ocr = lambda *args: ['V:20']
    result = search_compare.solve(req, ctx)
    assert all(v.chains[0].frames[1].frame_idx == 20 for v in result.results.values())
    assert ctx.elastic.calls == Counter(current=1, bm25=1, bm25p=1)


def test_compare_route_and_http_error_contracts():
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient
    from core.context import get_context
    from routers.tasks import router
    app = FastAPI()
    app.include_router(router)
    app.add_exception_handler(ValueError, lambda req, exc: JSONResponse({'detail': str(exc)}, status_code=400))
    app.add_exception_handler(RetrievalUnavailable, lambda req, exc: JSONResponse({'detail': str(exc)}, status_code=503))
    ctx = context()
    app.dependency_overrides[get_context] = lambda: ctx
    client = TestClient(app)
    payload = request().model_dump()
    assert set(client.post('/search/compare', json=payload).json()['results']) == {'current', 'bm25', 'bm25p'}
    assert client.post('/search/compare', json={'stages': [{'queries': ['scene']}]}).status_code == 400
    ctx.elastic.fail = 'bm25'
    assert client.post('/search/compare', json=payload).status_code == 503
