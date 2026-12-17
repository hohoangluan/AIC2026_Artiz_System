"""Chỉ ghi lại ocr_text (Gemma) cho frame có chữ khác bản đang nạp: Mongo + ES theo lô, không đụng shot/ASR/Milvus.
Ingest đầy đủ mất ~50 phút cho 600k frame dù chỉ OCR đổi; cái này vài phút.

    ./run.sh update-ocr /data/output/batch1/layer_3/gemma/snap/gemma_ocr.jsonl /data/output/batch2/...
"""
import json
import sys

from elasticsearch.helpers import bulk
from pymongo import UpdateOne

from indexdb.config import Config
from indexdb.elastic import ElasticStore
from indexdb.mongo import MongoStore

cfg = Config.from_env()
store, es = MongoStore(cfg), ElasticStore(cfg)
# Cùng biến đổi với ingest_batch1 ("_" -> cách) để kết quả y hệt ingest đầy đủ.
new = {r["frame_id"]: r["text"].replace("_", " ") for p in sys.argv[1:] for r in map(json.loads, open(p, encoding="utf-8"))}
cur = {d["_id"]: d.get("ocr_text") for d in store.frames.find({}, {"ocr_text": 1})}
changed = {k: v for k, v in new.items() if k in cur and cur[k] != v}
print(f"{len(new)} dòng Gemma, {len(changed)} frame đổi OCR", flush=True)
if changed:
    store.frames.bulk_write([UpdateOne({"_id": k}, {"$set": {"ocr_text": v}}) for k, v in changed.items()], ordered=False)
    ok, _ = bulk(es.client, ({"_op_type": "update", "_index": es.index_name, "_id": k, "doc": {"ocr_text": v}}
                             for k, v in changed.items()), chunk_size=2000, request_timeout=300)
    print(f"Mongo + ES: {ok} frame đã cập nhật", flush=True)
