"""Truy cập Milvus. Không file nào ngoài core/stores được import pymilvus."""
from typing import List, Optional

import numpy as np
from pymilvus import MilvusClient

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
        self.client = MilvusClient(uri or settings.MILVUS_URI)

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

        hits = self.client.search(
            collection_name=collection,
            data=[vector.tolist()],
            limit=limit,
            output_fields=_OUTPUT_FIELDS,
            filter=expr or "",
            search_params={"metric_type": "COSINE"},
        )[0]

        out = []
        for h in hits:
            e = h.get("entity", h)
            out.append(
                (
                    FrameRef(video_id=e["video_id"], frame_idx=int(e["frame_idx"])),
                    float(h["distance"]),
                )
            )
        return out

    def row_count(self, collection: str) -> int:
        return int(self.client.get_collection_stats(collection)["row_count"])

    def has(self, collection: str) -> bool:
        return self.client.has_collection(collection)
