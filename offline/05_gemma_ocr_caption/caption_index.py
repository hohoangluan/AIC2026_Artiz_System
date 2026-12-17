"""Nạp vector caption (caption_embed.py) vào Milvus collection caption_<model>: mỗi frame một dòng, frame trùng chép vector của caption giống hệt.
    python caption_index.py bge viemb"""
import os
import sys
from pathlib import Path

import numpy as np
from pymilvus import DataType, MilvusClient

from caption_embed import uniq

BATCH = 10000
c = MilvusClient(os.environ.get("MILVUS_URI", "http://localhost:19531"))
rows, texts = uniq()
pos = {t: i for i, t in enumerate(texts)}
it = c.query_iterator("siglip2_frames", batch_size=10000, output_fields=["frame_id", "video_id", "frame_idx"])
meta = {}
while b := it.next():
    meta.update((r["frame_id"], r) for r in b)
for e in sys.argv[1:]:
    name = f"caption_{e}"
    vec = np.concatenate([np.load(f) for f in sorted(Path("output/caption_vec", e).glob("[0-9][0-9][0-9][0-9].npy"))])
    assert len(vec) == len(texts), (len(vec), len(texts))
    c.drop_collection(name)
    schema = c.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("frame_id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("video_id", DataType.VARCHAR, max_length=32)
    schema.add_field("frame_idx", DataType.INT64)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=vec.shape[1])
    index = c.prepare_index_params()
    index.add_index(field_name="embedding", index_type="HNSW", metric_type="COSINE", params={"M": 16, "efConstruction": 200})
    c.create_collection(name, schema=schema, index_params=index)
    for i in range(0, len(rows), BATCH):
        c.insert(name, [{**meta[r["frame_id"]], "embedding": vec[pos[r["text"]]].astype(np.float32)} for r in rows[i:i + BATCH]])
    c.load_collection(name)
    print(name, c.get_collection_stats(name), flush=True)
