"""Immutable SQLite snapshot of frame ASR postings for full-corpus BM25P."""
import hashlib
import heapq
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from core.asr_ranking import BM25PConfig, score_documents
from core.errors import RetrievalUnavailable

SCHEMA_VERSION = 1


def _rows(con, columns, source, params):
    """SELECT gộp thành MỘT dòng JSON: sqlite3 nhả rồi giành lại GIL ở từng dòng, nên đọc hàng
    chục nghìn dòng lúc người khác đang tìm thì chậm gấp nhiều lần (đo 2026-12-17)."""
    cols = ",".join("json_group_array(%s)" % c for c in columns.split(","))
    return zip(*map(json.loads, con.execute("SELECT %s FROM %s" % (cols, source), params).fetchone()))


class AsrCorpus:
    @staticmethod
    def build(path, records, manifest):
        """Build atomically from (video_id, frame_idx, [(term,position),...]).

        Identical token streams share postings, but EVERY frame contributes
        to corpus size, df and length averages. Never replaces a valid artifact
        if iteration, duplicate frame validation or SQLite writing fails.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
        os.close(fd)
        con = sqlite3.connect(temporary)
        try:
            con.executescript("""
                CREATE TABLE metadata (value TEXT NOT NULL);
                CREATE TABLE texts (id INTEGER PRIMARY KEY, length INTEGER NOT NULL);
                CREATE TABLE documents (video_id TEXT NOT NULL, frame_idx INTEGER NOT NULL,
                    text_id INTEGER NOT NULL, PRIMARY KEY(video_id, frame_idx));
                CREATE INDEX documents_text ON documents(text_id);
                CREATE TABLE postings (term TEXT NOT NULL, text_id INTEGER NOT NULL,
                    positions TEXT NOT NULL, PRIMARY KEY(term,text_id));
            """)
            seen, digest, count = {}, hashlib.sha256(), 0
            for video_id, frame_idx, tokens in records:
                tokens = sorted(tokens, key=lambda t: (t[1], t[0]))
                if any(not isinstance(p, int) or p < 0 for _, p in tokens):
                    raise ValueError("ASR token positions must be nonnegative integers")
                if len({p for _, p in tokens}) != len(tokens):
                    raise ValueError("BM25P snapshot requires one token per position (no stacked synonyms)")
                encoded = json.dumps(tokens, ensure_ascii=False, separators=(",", ":"))
                hashed = hashlib.sha256(encoded.encode("utf-8")).digest()
                if hashed not in seen:
                    tid = len(seen)
                    seen[hashed] = tid
                    length = tokens[-1][1] + 1 if tokens else 0
                    con.execute("INSERT INTO texts VALUES (?,?)", (tid, length))
                    postings = defaultdict(list)
                    for term, position in tokens:
                        postings[term].append(position)
                    con.executemany("INSERT INTO postings VALUES (?,?,?)", [
                        (term, tid, json.dumps(ps, separators=(",", ":"))) for term, ps in postings.items()
                    ])
                con.execute("INSERT INTO documents VALUES (?,?,?)", (video_id, int(frame_idx), seen[hashed]))
                digest.update(json.dumps([video_id, int(frame_idx)], separators=(",", ":")).encode())
                digest.update(hashed)
                count += 1
            if not count:
                raise ValueError("Cannot build an empty ASR corpus")
            metadata = dict(manifest, schema_version=SCHEMA_VERSION, document_count=count,
                            unique_texts=len(seen), corpus_sha256=digest.hexdigest(),
                            built_at=datetime.now(timezone.utc).isoformat())
            con.execute("INSERT INTO metadata VALUES (?)", (json.dumps(metadata, ensure_ascii=False),))
            con.commit()
            if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("Invalid ASR snapshot")
            con.close()
            os.replace(temporary, path)
            return metadata
        finally:
            con.close()
            if os.path.exists(temporary):
                os.unlink(temporary)

    def __init__(self, path, expected_fingerprint=None):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise RetrievalUnavailable("BM25P needs a corpus: run backend/prepare_asr_corpus.py")
        try:
            with self._connect() as con:
                self.manifest = json.loads(con.execute("SELECT value FROM metadata").fetchone()[0])
                self.lengths = dict(con.execute("SELECT id,length FROM texts"))
                self.multiplicities = dict(con.execute("SELECT text_id,COUNT(*) FROM documents GROUP BY text_id"))
            if self.manifest.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("unsupported snapshot schema")
            self.validate(expected_fingerprint)
        except RetrievalUnavailable:
            raise
        except (sqlite3.Error, ValueError, TypeError, KeyError) as e:
            raise RetrievalUnavailable("Invalid BM25P snapshot; run prepare_asr_corpus.py: %s" % e)

    @contextmanager
    def _connect(self):
        # A separate readonly connection per call: safe across stage/mode pools.
        con = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        try:
            if hasattr(self, "manifest"):
                opened = json.loads(con.execute("SELECT value FROM metadata").fetchone()[0])
                if opened.get("corpus_sha256") != self.manifest.get("corpus_sha256"):
                    raise RetrievalUnavailable("BM25P snapshot was replaced during retrieval; retry")
            yield con
        finally:
            con.close()

    def validate(self, expected_fingerprint):
        if expected_fingerprint is not None and self.manifest.get("index_fingerprint") != expected_fingerprint:
            raise RetrievalUnavailable("BM25P corpus is stale; run prepare_asr_corpus.py")

    def search(self, query_tokens, top_k, video_ids=None, config=None):
        if not query_tokens or top_k <= 0:
            return []
        docs = defaultdict(dict)
        with self._connect() as con:
            for term in dict.fromkeys(query_tokens):
                for tid, ps in con.execute("SELECT text_id,positions FROM postings WHERE term=?", (term,)):
                    docs[tid][term] = json.loads(ps)
            scores = score_documents(query_tokens, docs, self.lengths, self.multiplicities, config or BM25PConfig())
            tids, scope = list(scores), set(video_ids) if video_ids else None

            def ranked_frames():
                for start in range(0, len(tids), 800):
                    chunk = tids[start:start + 800]
                    sql = "SELECT video_id,frame_idx,text_id FROM documents WHERE text_id IN (%s)" % ",".join("?" for _ in chunk)
                    for vid, idx, tid in con.execute(sql, chunk):
                        if scope is None or vid in scope:
                            yield (-scores[tid], vid, idx)

            # Every matching frame is scored before cutoff, without retaining
            # a Python object per corpus frame. Numeric frame_idx breaks ties.
            best = heapq.nsmallest(top_k, ranked_frames())
        return [("%s:%d" % (vid, idx), -negative) for negative, vid, idx in best]

    def search_csar(self, query_tokens, top_k, video_ids=None):
        """Rank every eligible frame by exact coverage, then one ordered chain.

        Coverage is counted across all matching postings first. The cutoff is
        the coverage of the top_k-th eligible frame, so all frames in that
        bucket remain eligible for positional scoring before final truncation.
        """
        if not query_tokens or top_k <= 0:
            return []
        from core.csar_ranking import score_number

        positions = defaultdict(dict)
        with self._connect() as con:
            for term in dict.fromkeys(query_tokens):
                for tid, encoded in _rows(con, "text_id,positions", "postings WHERE term=?", (term,)):
                    positions[tid][term] = encoded
            if not positions:
                return []

            scoped_frames = None
            if video_ids:
                scoped_frames = defaultdict(list)
                ids = list(dict.fromkeys(video_ids))
                for start in range(0, len(ids), 800):
                    chunk = ids[start:start + 800]
                    where = "documents WHERE video_id IN (%s)" % ",".join("?" for _ in chunk)
                    for vid, idx, tid in _rows(con, "video_id,frame_idx,text_id", where, chunk):
                        if tid in positions:
                            scoped_frames[tid].append((vid, idx))
                eligible = {tid: len(frames) for tid, frames in scoped_frames.items()}
            else:
                eligible = {tid: self.multiplicities[tid] for tid in positions}
            if not eligible:
                return []

            by_coverage = defaultdict(int)
            for tid, count in eligible.items():
                by_coverage[len(positions[tid])] += count
            seen = 0
            cutoff = min(by_coverage)
            for coverage in sorted(by_coverage, reverse=True):
                seen += by_coverage[coverage]
                if seen >= top_k:
                    cutoff = coverage
                    break
            # Giải mã vị trí SAU khi cắt theo coverage: phần lớn transcript khớp bị loại ở đây.
            scored = {tid: score_number(query_tokens, {t: json.loads(ps) for t, ps in positions[tid].items()})
                      for tid in eligible if len(positions[tid]) >= cutoff}
            # Chỉ giữ các mức điểm đủ lấp top_k frame (trọn mức cuối, vì hoà điểm phân bằng video/frame).
            seen, floor = 0, None
            for tid in sorted(scored, key=scored.get, reverse=True):
                if seen >= top_k and scored[tid] < floor:
                    break
                seen, floor = seen + eligible[tid], scored[tid]
            scored = {tid: score for tid, score in scored.items() if score >= floor}

            def ranked_frames():
                if scoped_frames is not None:
                    for tid, frames in scoped_frames.items():
                        if tid in scored:
                            for vid, idx in frames:
                                yield (-scored[tid], vid, idx)
                    return
                tids = list(scored)
                for start in range(0, len(tids), 800):
                    chunk = tids[start:start + 800]
                    where = "documents WHERE text_id IN (%s)" % ",".join("?" for _ in chunk)
                    for vid, idx, tid in _rows(con, "video_id,frame_idx,text_id", where, chunk):
                        yield (-scored[tid], vid, idx)

            best = heapq.nsmallest(top_k, ranked_frames())
        return [("%s:%d" % (vid, idx), -negative) for negative, vid, idx in best]
