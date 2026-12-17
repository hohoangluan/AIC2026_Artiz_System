"""Truy cập Milvus. Không file nào ngoài core/stores được import pymilvus."""
import threading
from typing import List, Optional

import numpy as np
from pymilvus import MilvusClient, MilvusException

from config import settings
from core.schemas import FrameRef

# CHỈ hai trường, và đây là quyết định về TỐC ĐỘ chứ không phải gọn gàng.
#
# pymilvus dựng kết quả phía client bằng Python thuần và GIỮ GIL suốt lúc đó, nên
# mỗi trường thừa là CPU nhân với top_k (mặc định 5000) nhân với số câu nhân với
# số giai đoạn — mà cả backend chỉ có một GIL. Đo 2026-08-12 trên kho thật,
# top_k=5000: 5 trường **0,158s**, 2 trường **0,094s** (−40%). Chính đường này là
# phần lớn CPU của một lượt /search.
#
# Bỏ được `frame_id`/`shot_id`/`timestamp_ms` vì KHÔNG nơi nào đọc chúng từ kết
# quả retrieval: align/fusion/ranking chỉ dùng `video_id`+`frame_idx`, còn màn
# soi frame lấy metadata đầy đủ từ Mongo qua `/frame/info`. `FrameRef` để chúng
# ở giá trị mặc định (`""`/`0`) — thêm lại thì phải đo lại chỗ này.
_OUTPUT_FIELDS = ["video_id", "frame_idx"]


class MilvusStore:
    def __init__(self, uri: str = None):
        self.uri = uri or settings.MILVUS_URI
        # dedicated: client thường dùng chung handler theo URI, tạo lại vẫn dính kênh gRPC đã đóng.
        self.client = MilvusClient(self.uri, dedicated=True)
        self._lock = threading.Lock()

    def _call(self, f):
        """Milvus restart làm kênh gRPC đóng hẳn, pymilvus không tự nối lại —
        backend 503 mãi dù Milvus đã sống (gặp thật 2026-09-24). Nối lại một lần rồi thử lại."""
        client = self.client
        try:
            return f(client)
        except MilvusException:
            with self._lock:
                # Nhánh fusion chạy song song: chỉ thread đầu tiên thay client, thread sau dùng luôn client mới.
                if self.client is client:
                    client.close()
                    self.client = MilvusClient(self.uri, dedicated=True)
            return f(self.client)

    def search(
        self,
        collection: str,
        vector: np.ndarray,
        limit: int,
        video_ids: Optional[List[str]] = None,
    ) -> List[tuple]:
        """Tìm k láng giềng gần nhất. Trả list (FrameRef, score).

        video_ids: nếu có thì đẩy điều kiện xuống Milvus thay vì lọc sau, để
        limit đếm trên số hit đã lọc chứ không bị các video khác chiếm chỗ.
        """
        expr = None
        if video_ids:
            quoted = ", ".join('"%s"' % v for v in video_ids)
            expr = "video_id in [%s]" % quoted

        hits = self._call(
            lambda c: c.search(
                collection_name=collection,
                data=[vector.tolist()],
                limit=limit,
                output_fields=_OUTPUT_FIELDS,
                filter=expr or "",
                search_params={"metric_type": "COSINE"},
            )
        )[0]

        out = []
        for h in hits:
            e = h["entity"]
            out.append(
                (
                    FrameRef(video_id=e["video_id"], frame_idx=int(e["frame_idx"])),
                    float(h["distance"]),
                )
            )
        return out

    def near_duplicates(self, collection: str, refs: List[FrameRef], radius: float) -> List[List[tuple]]:
        """Mỗi ref → mọi frame trong kho có cosine ≥ radius với vector ĐÃ LƯU của
        nó, sắp giảm dần. Lấy vector từ Milvus chứ không encode lại: không cần GPU.
        HNSW sót một phần cụm vector giống hệt nhau (intro `L26_V315:0`: 63/487
        frame, tăng `ef` không đỡ) — chấp nhận, theo quyết định người dùng."""
        expr = " or ".join('(video_id == "%s" and frame_idx == %d)' % (r.video_id, r.frame_idx) for r in refs)
        rows = self._call(lambda c: c.query(collection, filter=expr, output_fields=["video_id", "frame_idx", "embedding"]))
        vecs = {(r["video_id"], int(r["frame_idx"])): r["embedding"] for r in rows}
        missing = [r for r in refs if (r.video_id, r.frame_idx) not in vecs]
        if missing:
            raise ValueError("Không có vector cho frame loại trừ %s:%d" % (missing[0].video_id, missing[0].frame_idx))
        res = self._call(
            lambda c: c.search(
                collection_name=collection,
                data=[vecs[(r.video_id, r.frame_idx)] for r in refs],
                limit=settings.MILVUS_MAX_TOP_K,
                output_fields=_OUTPUT_FIELDS,
                search_params={"metric_type": "COSINE", "params": {"radius": radius, "range_filter": 1.01}},
            )
        )
        return [
            [(FrameRef(video_id=h["entity"]["video_id"], frame_idx=int(h["entity"]["frame_idx"])), float(h["distance"])) for h in hits]
            for hits in res
        ]

    def row_count(self, collection: str) -> int:
        return int(self._call(lambda c: c.get_collection_stats(collection))["row_count"])

    def has(self, collection: str) -> bool:
        return self._call(lambda c: c.has_collection(collection))
