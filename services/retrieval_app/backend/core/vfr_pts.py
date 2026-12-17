"""pts_ms thật cho video VFR (N001–N100, camera giao thông).

BTC (2026-09-25): các video này encode ở frame rate thay đổi, `frame_idx/fps`
sai — nộp KIS/QA bằng `pts_time*1000` thay cho frame_idx. Bảng tra sinh bằng
`offline/02_keyframe_extraction/gen_pts_table.py`, xem `config.settings.N_PTS_MS_PATH`.
"""
import json
from functools import lru_cache
from typing import Optional

from config.settings import N_PTS_MS_PATH


@lru_cache(maxsize=1)
def _table() -> dict:
    if not N_PTS_MS_PATH.exists():
        return {}
    return {
        (row := json.loads(line))["video_id"]: row["pts_ms"]
        for line in N_PTS_MS_PATH.read_text().splitlines()
    }


def pts_ms(video_id: str, frame_idx: int) -> Optional[int]:
    """None nếu video không thuộc nhóm VFR hoặc frame_idx ngoài phạm vi —
    caller tự lùi về frame_idx/fps."""
    pts = _table().get(video_id)
    if pts is None or not (0 <= frame_idx < len(pts)):
        return None
    return pts[frame_idx]
