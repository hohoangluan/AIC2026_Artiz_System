"""Truy cập MongoDB — metadata frame/shot/video và giỏ đáp án."""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pymongo import MongoClient

from config import settings
from core.schemas import FrameRef


class MongoStore:
    def __init__(self, uri: str = None, db: str = None):
        self.client = MongoClient(uri or settings.MONGO_URI)
        self.db = self.client[db or settings.MONGO_DB]
        self.frames = self.db["frames"]
        self.shots = self.db["shots"]
        self.videos = self.db["videos"]
        self.baskets = self.client[settings.BASKET_DB]["baskets"]
        # Round1Store dùng riêng — nộp bài vòng sơ tuyển, tách khỏi giỏ DRES.
        self.round1 = self.client[settings.BASKET_DB]["round1_submissions"]
        # VerdictsStore — phán quyết DRES (CORRECT/WRONG/...) mỗi lần nộp,
        # xem submission/verdicts.py.
        self.verdicts = self.client[settings.BASKET_DB]["dres_verdicts"]
        self._video_cache: Dict[str, dict] = {}
        self._fps_cache: Dict[str, float] = {}
        self._path_cache: Dict[Tuple[str, int], Optional[Path]] = {}

    # ── frame ────────────────────────────────────────────────────────────
    def get_frame(self, video_id: str, frame_idx: int) -> Optional[dict]:
        return self.frames.find_one({"video_id": video_id, "frame_idx": frame_idx})

    # ── video / shot ─────────────────────────────────────────────────────
    def get_video(self, video_id: str) -> Optional[dict]:
        if video_id in self._video_cache:
            return self._video_cache[video_id]
        v = self.videos.find_one({"_id": video_id})
        if v:
            self._video_cache[video_id] = v
        return v

    def list_video_ids(self) -> List[str]:
        return sorted(self.videos.distinct("_id"))

    def list_frames_by_video(self, video_ids: List[str]) -> List[FrameRef]:
        """Mọi keyframe của các video này, tăng dần theo (video_id, frame_idx).

        Dùng khi `Filters.video_ids` là TÍN HIỆU DUY NHẤT của một dòng (không
        chữ, không ocr/asr/object) — nếu không có nhánh này, dòng "chỉ chọn
        video" luôn trả rỗng vì video_ids tự nó chỉ là phạm vi thu hẹp các
        nhánh khác (xem core/retrieval.py::search() nhánh `video_alone`).
        """
        docs = self.frames.find({"video_id": {"$in": video_ids}})
        frames = [
            FrameRef(
                video_id=d["video_id"],
                frame_idx=d["frame_idx"],
                keyframe_id=str(d.get("_id", "")),
                shot_id=d.get("shot_id") or "",
                timestamp_ms=int(d.get("timestamp_ms") or 0),
            )
            for d in docs
        ]
        frames.sort(key=lambda f: (f.video_id, f.frame_idx))
        return frames

    def list_keyframes(self, video_id: str) -> List[int]:
        """frame_idx của MỌI keyframe đã index cho video này, tăng dần.

        `frames` chỉ chứa keyframe (không phải mọi frame gốc của mp4) nên danh
        sách này chính là cái nhìn tổng quan cả video trước khi nhích xuống
        mức frame gốc bằng /frame/neighbors.

        `set()` vì ingest có thể ghi hai bản ghi cùng `frame_idx` (đã thấy
        frame_idx=0 hai lần ở L21_V014): lưới UI dùng frame_idx làm React key
        nên trùng là hai ô ảnh y hệt nhau và một cảnh báo key trùng.
        """
        return sorted({d["frame_idx"] for d in self.frames.find({"video_id": video_id}, {"frame_idx": 1})})

    def get_fps(self, video_id: str) -> float:
        if video_id in self._fps_cache:
            return self._fps_cache[video_id]
        v = self.get_video(video_id)
        fps = float(v["fps"]) if v and v.get("fps") else 25.0
        self._fps_cache[video_id] = fps
        return fps

    def get_shot_bounds(self, video_id: str, frame_idx: int) -> Tuple[Optional[int], Optional[int]]:
        """Biên [start_frame, end_frame] của shot chứa frame này.

        Trả (None, None) khi video chưa chạy shot detection — đúng với dữ liệu
        batch1 hiện tại (chỉ 2 video K01 có shots). Nơi gọi phải coi None là
        "không có ràng buộc", không được coi là 0.
        """
        s = self.shots.find_one(
            {"video_id": video_id, "start_frame": {"$lte": frame_idx}, "end_frame": {"$gte": frame_idx}}
        )
        return (s["start_frame"], s["end_frame"]) if s else (None, None)

    # ── đường dẫn ảnh trên đĩa ───────────────────────────────────────────
    def resolve_image_path(self, video_id: str, frame_idx: int) -> Optional[Path]:
        """Thử lần lượt các gốc trong KEYFRAME_ROOTS, rồi PIPELINE_G_ROOT/<video_id>/.

        batch1 (pipeline_g) ghi image_path là tên file TRẦN, không kèm
        video_id — root thường (KEYFRAME_ROOTS) không bao giờ khớp cho batch
        này, phải tự chèn video_id vào giữa.
        """
        key = (video_id, frame_idx)
        if key in self._path_cache:
            return self._path_cache[key]
        doc = self.get_frame(video_id, frame_idx)
        path = None
        if doc and doc.get("image_path"):
            candidates = [root / doc["image_path"] for root in settings.KEYFRAME_ROOTS]
            candidates.append(settings.PIPELINE_G_ROOT / video_id / doc["image_path"])
            for p in candidates:
                if p.exists():
                    path = p
                    break
        self._path_cache[key] = path
        return path
