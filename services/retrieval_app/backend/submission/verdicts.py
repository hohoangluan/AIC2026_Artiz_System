"""Phán quyết DRES (CORRECT/WRONG/INDETERMINATE/UNDECIDABLE/PARTIALLY_CORRECT)
cho mỗi frame đã nộp — xem AGENTS.md §3.5.

Mỗi lần nộp lên DRES (`POST /submit`) trả về đúng MỘT phán quyết cho cả
submission đó (`SuccessfulSubmissionsStatus.submission`, xác nhận qua OpenAPI
sống của DRES 2.0.5 — không phải suy đoán). Khoá theo `task` (tên task ĐANG
ACTIVE trên DRES lúc nộp — `DresClient.current_task()`), KHÔNG theo query_id
của giỏ: phán quyết là sự thật khách quan về một (video_id, frame_idx) trong
NGỮ CẢNH của một câu hỏi cụ thể, không phải trạng thái riêng của người nộp.
Khoá theo task cũng CHÍNH LÀ cách "chỉ hiện tới khi BTC chuyển sang câu khác"
tự nhiên có, không cần dọn tay: BTC đổi task thì `current_task()` đổi theo,
UI đọc `GET /verdicts` của task mới không còn thấy phán quyết của task cũ.
"""
from typing import List, Tuple

from core.stores.mongo import MongoStore


class Verdicts(object):
    def __init__(self, mongo: MongoStore):
        self.col = mongo.verdicts

    def record(self, task: str, user: str, verdict: str, frames: List[Tuple[str, int]]) -> None:
        """Ghi cùng một phán quyết cho một hoặc nhiều frame — TRAKE nộp N
        giai đoạn trong MỘT lần gọi `/submit` nên cả N frame đều mang đúng
        phán quyết của lần nộp đó. Upsert theo (task, video_id, frame_idx):
        nộp lại cùng frame thì phán quyết mới ĐÈ phán quyết cũ."""
        for video_id, frame_idx in frames:
            doc_id = "%s|%s|%d" % (task, video_id, frame_idx)
            self.col.update_one(
                {"_id": doc_id},
                {
                    "$set": {
                        "task": task,
                        "video_id": video_id,
                        "frame_idx": frame_idx,
                        "verdict": verdict,
                        "user": user,
                    }
                },
                upsert=True,
            )

    def list(self, task: str) -> List[dict]:
        return [
            {
                "video_id": d["video_id"],
                "frame_idx": d["frame_idx"],
                "verdict": d["verdict"],
                "user": d["user"],
            }
            for d in self.col.find({"task": task})
        ]
