"""Compare independent ASR rankings while sharing all other retrieval work."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from config import settings
from core import search as search_core
from core.fusion import fused_search, rrf_fuse
from core.retrieval import prepare_search, _WEIGHTS
from core.schemas import CompareResponse, CompareResult, SearchRequest

MODES = ('current', 'bm25', 'bm25p')


def solve(req: SearchRequest, ctx) -> CompareResponse:
    if not any((st.filters.asr or '').strip() for st in req.stages):
        raise ValueError('ASR comparison requires at least one nonblank ASR query')
    started = perf_counter()
    encoder, translations, hidden, exclusions = search_core.prepare_request(req, ctx)
    preparation_ms = (perf_counter() - started) * 1000

    def stage(st):
        preparation_started = perf_counter()
        branches, candidates = prepare_search(
            encoder=encoder, milvus=ctx.milvus, elastic=ctx.elastic,
            queries=st.queries, filters=st.filters, top_k=req.top_k,
            min_match=st.effective_min_match(), read_api=ctx.read_api,
            mongo=ctx.mongo, image_refs=st.image_refs, translations=translations,
        )
        stage_preparation_ms = (perf_counter() - preparation_started) * 1000
        asr = branches.pop('asr', None)
        if asr is not None:
            branches['asr_current'] = asr
            text = st.filters.asr.strip()
            for mode in MODES[1:]:
                branches['asr_' + mode] = lambda mode=mode: ctx.elastic.search_asr(
                    text, req.top_k, st.filters.video_ids, mode=mode)
        ranked, elapsed = {}, {}

        def capture(name, branch):
            def run():
                begin = perf_counter()
                ranked[name] = branch()
                elapsed[name] = (perf_counter() - begin) * 1000
                return ranked[name]
            return run

        # Reuse the established required-branch error boundary (503, no partial).
        fused_search({name: capture(name, branch) for name, branch in branches.items()}, {}, settings.RRF_K)
        # Preserve preparation order, independent of branch completion order.
        shared = {name: ranked[name] for name in branches if not name.startswith('asr_')}
        output, postprocess = {}, {}
        for mode in MODES:
            begin = perf_counter()
            signals = dict(shared)
            if asr is not None:
                signals['asr'] = ranked['asr_' + mode]
            output[mode] = [c for c in candidates(rrf_fuse(signals, _WEIGHTS, settings.RRF_K))
                            if (c.frame.video_id, c.frame.frame_idx) not in hidden]
            postprocess[mode] = (perf_counter() - begin) * 1000
        shared_ms = stage_preparation_ms + max([elapsed[name] for name in shared] or [0.])
        return output, elapsed, postprocess, shared_ms

    with ThreadPoolExecutor(max_workers=min(8, len(req.stages))) as executor:
        stages = list(executor.map(stage, req.stages))
    results = {}
    for mode in MODES:
        begin = perf_counter()
        chains, total = search_core.assemble(req, [s[0][mode] for s in stages])
        results[mode] = CompareResult(chains=chains, total=total, timings={
            'asr_ms': max([s[1].get('asr_' + mode, 0.) for s in stages]),
            'postprocess_ms': (perf_counter() - begin) * 1000 + sum(s[2][mode] for s in stages),
        })
    return CompareResponse(results=results, translations=translations, exclusions=exclusions,
                           shared_ms=preparation_ms + max(s[3] for s in stages),
                           comparison_elapsed_ms=(perf_counter() - started) * 1000)
