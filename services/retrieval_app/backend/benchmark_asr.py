"""Standalone ASR benchmark; labels are optional and never manufactured."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time

METHODS = ('current', 'bm25', 'bm25p', 'paper_unigram')
CUTOFFS = (1, 5, 20, 50, 100)


def _frame_key(value):
    if isinstance(value, dict):
        if set(value) != {'video_id', 'frame_idx'}:
            raise ValueError('frame objects require video_id and frame_idx only')
        video, frame = value['video_id'], value['frame_idx']
    elif isinstance(value, str) and ':' in value:
        video, frame = value.rsplit(':', 1)
        if not frame.isdigit():
            raise ValueError('frame keys require video_id:nonnegative_integer')
        frame = int(frame)
    else:
        raise ValueError('relevant_frames requires frame keys or frame objects')
    if not isinstance(video, str) or not video or ':' in video or type(frame) is not int or frame < 0:
        raise ValueError('invalid video_id or frame_idx')
    return '{}:{}'.format(video, frame)


def validate_query(query):
    if not isinstance(query, dict) or set(query) - {'qid', 'asr', 'video_ids', 'relevant_frames', 'relevant_intervals'}:
        raise ValueError('allowed fields: qid, asr, video_ids, relevant_frames, relevant_intervals')
    if not isinstance(query.get('qid'), str) or not query['qid'].strip() or not isinstance(query.get('asr'), str) or not query['asr'].strip():
        raise ValueError('qid and asr must be nonblank strings')
    result = dict(query)
    if 'video_ids' in query and (not isinstance(query['video_ids'], list) or any(not isinstance(v, str) or not v for v in query['video_ids'])):
        raise ValueError('video_ids must be a list of video ID strings')
    if 'relevant_frames' in query:
        if not isinstance(query['relevant_frames'], list):
            raise ValueError('relevant_frames must be a list')
        result['relevant_frames'] = [_frame_key(v) for v in query['relevant_frames']]
    if 'relevant_intervals' in query:
        intervals = query['relevant_intervals']
        if not isinstance(intervals, list):
            raise ValueError('relevant_intervals must be a list')
        for interval in intervals:
            if not isinstance(interval, dict) or set(interval) != {'video_id', 'start_frame', 'end_frame'}:
                raise ValueError('interval requires video_id, start_frame, end_frame')
            _frame_key({'video_id': interval['video_id'], 'frame_idx': interval['start_frame']})
            _frame_key({'video_id': interval['video_id'], 'frame_idx': interval['end_frame']})
            if interval['end_frame'] < interval['start_frame']:
                raise ValueError('end_frame must be >= start_frame (inclusive)')
    return result


def quality_metrics(keys, query):
    query = validate_query(query)
    if 'relevant_frames' not in query and 'relevant_intervals' not in query:
        return None
    frames = set(query.get('relevant_frames', []))
    def relevant(key):
        if key in frames:
            return True
        video, frame = key.rsplit(':', 1)
        return any(i['video_id'] == video and i['start_frame'] <= int(frame) <= i['end_frame'] for i in query.get('relevant_intervals', []))
    ranks = [rank for rank, key in enumerate(keys, 1) if relevant(key)]
    first = min(ranks) if ranks else math.inf
    metrics = {'R@{}'.format(k): float(first <= k) for k in CUTOFFS}
    metrics['mean_recall'] = sum(metrics.values()) / len(CUTOFFS)
    metrics['MRR'] = 0.0 if not ranks else 1.0 / first
    return metrics


def _percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def run_benchmark(store, queries, seed=0, warmups=1, repeats=3, top_k=100):
    if warmups < 0 or repeats < 1 or top_k < 100:
        raise ValueError('warmups >= 0, repeats >= 1, top_k >= 100 required')
    queries = [validate_query(q) for q in queries]
    if not queries or len({q['qid'] for q in queries}) != len(queries):
        raise ValueError('input must contain queries with unique qid')
    config = store.bm25p_config()
    manifest = {'created_at': datetime.now(timezone.utc).isoformat(), 'index': None, 'snapshot': None, 'seed': seed, 'warmups': warmups, 'repeats': repeats, 'top_k': top_k, 'bm25p_config': asdict(config), 'paper_unigram_config': asdict(replace(config, alpha2=0)), 'queries': queries, 'metric_definition': 'R@k is per-query hit success; mean_recall averages R@1/5/20/50/100; MRR uses first relevant rank up to top_k; failed runs excluded from quality'}
    try:
        manifest['index'] = store.asr_index_manifest()
    except Exception as exc:
        manifest['index_error'] = {'type': type(exc).__name__, 'message': str(exc)}
    rng = random.Random(seed)
    runs, warmup_runs = [], []
    for repetition in range(-warmups, repeats):
        jobs = [(query, method) for query in queries for method in METHODS]
        rng.shuffle(jobs)
        for query, method in jobs:
            started = time.perf_counter()
            ranking, error = [], None
            try:
                pairs = store.search_asr_scored(query['asr'], top_k, video_ids=query.get('video_ids'), mode='bm25p' if method == 'paper_unigram' else method, config=replace(config, alpha2=0) if method == 'paper_unigram' else None)
                ranking = [{'key': key, 'score': float(score)} for key, score in pairs]
                if any(not math.isfinite(row['score']) for row in ranking):
                    raise ValueError('nonfinite raw score')
            except Exception as exc:
                error = {'type': type(exc).__name__, 'message': str(exc)}
            elapsed = (time.perf_counter() - started) * 1000
            record = {'qid': query['qid'], 'method': method, 'repetition': repetition, 'latency_ms': elapsed, 'ranking': ranking, 'error': error, 'quality': None if error else quality_metrics([r['key'] for r in ranking], query)}
            (warmup_runs if repetition < 0 else runs).append(record)
    try:
        manifest['snapshot'] = store._asr_corpus().manifest
    except Exception as exc:
        manifest['snapshot_error'] = {'type': type(exc).__name__, 'message': str(exc)}
    summary = {}
    for method in METHODS:
        measured = [r for r in runs if r['method'] == method]
        successful = [r for r in measured if r['error'] is None]
        labelled = [r['quality'] for r in successful if r['quality'] is not None]
        summary[method] = {'run_count': len(measured), 'successful_count': len(successful), 'error_count': len(measured) - len(successful), 'labelled_successful_count': len(labelled), 'p50_ms': _percentile([r['latency_ms'] for r in successful], .5), 'p95_ms': _percentile([r['latency_ms'] for r in successful], .95), 'quality': {key: sum(q[key] for q in labelled) / len(labelled) for key in labelled[0]} if labelled else None}
    return {'manifest': manifest, 'summary': summary, 'warmup_runs': warmup_runs, 'runs': runs}


def main():
    parser = argparse.ArgumentParser(description='Benchmark standalone ASR current/BM25 without fuzzy/BM25P and paper unigram (alpha2=0); no fusion or GPU. JSONL fields: qid (unique nonblank string), asr (nonblank string), optional video_ids (string list), relevant_frames (video_id:frame_idx strings or {video_id,frame_idx}), relevant_intervals ({video_id,start_frame,end_frame}, inclusive). Missing both label fields means quality=null; explicit empty labels means known no relevant frames.')
    parser.add_argument('input', type=Path, help='UTF-8 JSONL query file; no invented ground truth')
    parser.add_argument('--output', type=Path, required=True, help='JSON report with manifests, raw scores/errors and summaries')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--warmups', type=int, default=1, help='unmeasured rounds, still recorded')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--top-k', type=int, default=100, help='at least 100 for all recall cutoffs')
    args = parser.parse_args()
    raw = args.input.read_bytes()
    try:
        queries = [validate_query(json.loads(line)) for line in raw.decode('utf-8').splitlines() if line.strip()]
        from core.stores.elastic import ElasticStore
        result = run_benchmark(ElasticStore(), queries, args.seed, args.warmups, args.repeats, args.top_k)
    except ValueError as exc:
        parser.error(str(exc))
    result['manifest']['input'] = {'path': str(args.input.resolve()), 'sha256': hashlib.sha256(raw).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result['summary'], ensure_ascii=False, indent=2))
    return 1 if any(s['error_count'] for s in result['summary'].values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
