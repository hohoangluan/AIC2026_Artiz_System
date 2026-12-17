"""Chỉ ghi field caption (Mongo + ES theo lô) cho frame có caption khác bản đang nạp.

    ./run.sh update-caption /data/output/caption_final.jsonl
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
new = {r["frame_id"]: r["text"] for p in sys.argv[1:] for r in map(json.loads, open(p, encoding="utf-8"))}
cur = {d["_id"]: d.get("caption") for d in store.frames.find({}, {"caption": 1})}
changed = {k: v for k, v in new.items() if k in cur and cur[k] != v}
print(f"{len(new)} caption, {len(changed)} frame đổi", flush=True)
if changed:
    store.frames.bulk_write([UpdateOne({"_id": k}, {"$set": {"caption": v}}) for k, v in changed.items()], ordered=False)
    print(f"Mongo: {len(changed)} frame đã cập nhật", flush=True)
# ES cập nhật toàn bộ (idempotent) vì lần chạy dở có thể đã ghi Mongo mà chưa xong ES.
ok, errs = bulk(es.client, ({"_op_type": "update", "_index": es.index_name, "_id": k, "doc": {"caption": v}}
                            for k, v in new.items()), chunk_size=2000, request_timeout=300, raise_on_error=False)
print(f"ES: {ok} frame đã cập nhật, {len(errs)} lỗi", flush=True)
for e in errs[:3]:
    print(e)
