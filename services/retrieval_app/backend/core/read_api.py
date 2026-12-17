"""Client REST cho AIC2026 Read API (services/indexing, xem services/indexing/api/main.py).

Wrapper HTTP quanh CÙNG MỘT Milvus mà backend này cũng nối trực tiếp
(milvus-standalone, cổng host 19531 — trùng `MILVUS_URI` ở đây, xem
services/indexing/docker-compose.yaml). Dùng cho đúng một việc: search vector khi đã
chốt ĐÚNG MỘT video_id — theo yêu cầu người dùng (2026-08-09, "tối ưu thời
gian, chấp nhận chỉ filter được 1 video 1 lúc") để bỏ qua nhánh
soft_intersect phía sau vốn không cần khi phạm vi chỉ còn một
video. Không phải phụ thuộc bắt buộc: lỗi/không chạy thì nơi gọi (xem
core/retrieval.py::retrieve_per_query) tự lùi về Milvus tại chỗ.
"""
from typing import List, Tuple

import httpx

from config import settings
from core.schemas import FrameRef


class ReadApiError(Exception):
    pass


class ReadApiClient:
    def __init__(self):
        self.base_url = settings.READ_API_BASE_URL.rstrip("/")
        self.api_key = settings.READ_API_KEY

    def search_vector(
        self, model: str, vector, video_id: str, top_k: int
    ) -> List[Tuple[FrameRef, float]]:
        # vector là hàng numpy (Encoder.encode_text trả np.ndarray) — .tolist()
        # đổi sang float Python thuần, numpy.float32 không tự serialize JSON.
        vec = vector.tolist() if hasattr(vector, "tolist") else list(vector)
        r = httpx.post(
            "%s/search/vector" % self.base_url,
            headers={"X-API-Key": self.api_key},
            json={"model": model, "vector": vec, "video_ids": [video_id], "top_k": top_k},
            timeout=10,
        )
        if r.status_code != 200:
            raise ReadApiError("Read API /search/vector loi: %s %s" % (r.status_code, r.text))
        return [
            (
                FrameRef(
                    video_id=h["video_id"],
                    frame_idx=int(h["frame_idx"]),
                    keyframe_id=str(h.get("keyframe_id") or ""),
                    shot_id=h.get("shot_id") or "",
                    timestamp_ms=int(h.get("timestamp_ms") or 0),
                ),
                float(h["score"]),
            )
            for h in r.json()
        ]
