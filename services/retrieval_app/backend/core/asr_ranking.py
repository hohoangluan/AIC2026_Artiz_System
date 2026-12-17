"""He, Huang & Zhou (2011), BM25P: unigram + unordered bigram NC.

Eq. 1–3, 7–8 and §4.1. No fuzzy, phrase bonus, IDF clipping, or candidate
preselection. See docs/asr-bm25p.md for paper errata and AIC initial parameters.
"""
import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Mapping, Sequence


@dataclass(frozen=True)
class BM25PConfig:
    k1: float = 1.2
    k3: float = 1000.0
    b1: float = 0.75
    b2: float = 0.75
    alpha1: float = 1.0
    alpha2: float = 1.0
    window: int = 8

    def __post_init__(self):
        values = (self.k1, self.k3, self.b1, self.b2, self.alpha1, self.alpha2)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("BM25P parameters must be finite")
        if self.k1 <= 0 or self.k3 < 0 or not 0 <= self.b1 <= 1 or not 0 <= self.b2 <= 1:
            raise ValueError("BM25P requires k1>0, k3>=0 and b in [0,1]")
        if self.alpha1 < 0 or self.alpha2 < 0:
            raise ValueError("BM25P alpha must be nonnegative")
        if not isinstance(self.window, int) or self.window < 2:
            raise ValueError("BM25P window must be an integer >=2")


def _window_intervals(positions, length, window):
    """Union of window starts containing any occurrence; input sorted positions."""
    out = []
    for p in positions:
        lo, hi = max(0, p - window + 1), min(p, length - window)
        if lo > hi:
            continue
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return out


def nc_frequency(a: Sequence[int], b: Sequence[int], length: int, window: int) -> int:
    """Count overlapping full windows containing both distinct terms, once/window.

    Intersect unions of integer window-start intervals. O(len(a)+len(b)); does
    not count occurrence pairs (one window can contain several of each term).
    """
    left = _window_intervals(a, length, window)
    right = _window_intervals(b, length, window)
    i = j = count = 0
    while i < len(left) and j < len(right):
        lo = max(left[i][0], right[j][0])
        hi = min(left[i][1], right[j][1])
        count += max(hi - lo + 1, 0)
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return count


def score_documents(
    query_tokens: Sequence[str],
    documents: Mapping[int, Mapping[str, Sequence[int]]],
    lengths: Mapping[int, int],
    multiplicities: Mapping[int, int],
    config: BM25PConfig,
) -> Dict[int, float]:
    """Score all matching texts using full-corpus frame statistics.

    Identical token streams may be stored once. Multiplicity is the number of
    frame documents represented by each text. lengths/multiplicities cover the
    FULL corpus; documents may contain just query-term postings for their full
    union (never a top-N subset). No video filtering before df calculation.
    """
    qtf = Counter(query_tokens)
    n = sum(multiplicities.values())
    if not qtf or not n:
        return {}
    avg1 = sum(lengths[d] * m for d, m in multiplicities.items()) / n
    avg2 = sum(max(lengths[d] - 1, 0) * m for d, m in multiplicities.items()) / n
    qtw = {t: (config.k3 + 1) * f / (config.k3 + f) for t, f in qtf.items()}
    scores = {d: 0.0 for d, ts in documents.items() if any(ts.get(t) for t in qtf)}

    def add(freqs, order, weight, alpha):
        if not freqs or not alpha:
            return
        df = sum(multiplicities[d] for d in freqs)
        idf = math.log((n - df + .5) / (df + .5))
        avg, b = (avg1, config.b1) if order == 1 else (avg2, config.b2)
        for d, tf in freqs.items():
            ln = max(lengths[d] - order + 1, 0)
            norm = ln / avg if avg > 0 else 0.0
            k = config.k1 * (1 - b + b * norm)
            scores[d] += alpha * idf * (config.k1 + 1) * tf / (k + tf) * weight

    term_docs = {}
    for term in qtf:
        term_docs[term] = {d: ts[term] for d, ts in documents.items() if ts.get(term)}
        add({d: len(ps) for d, ps in term_docs[term].items()}, 1, qtw[term], config.alpha1)
    if config.alpha2:
        for a, b in combinations(sorted(qtf), 2):
            freq = {}
            for d in term_docs[a].keys() & term_docs[b].keys():
                tf = nc_frequency(term_docs[a][d], term_docs[b][d], lengths[d], config.window)
                if tf:
                    freq[d] = tf
            add(freq, 2, (qtw[a] + qtw[b]) / 2, config.alpha2)
    return scores
