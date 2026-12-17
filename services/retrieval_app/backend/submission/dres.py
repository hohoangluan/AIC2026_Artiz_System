"""Client DRES REST — nộp đáp án lên server chấm điểm cuộc thi.

Luồng bắt buộc (xem `DRES Submission Guide.md` ở gốc repo):
login -> sessionId -> evaluation ACTIVE -> POST /submit/{evaluationID}?session=...

sessionId/evaluationID được cache trong instance để không phải login lại mỗi
lần nộp; một lần 401 thì coi phiên đã hết hạn và login lại đúng một lần.
Đáp án đã nộp thành công cũng được nhớ theo task để chặn nộp trùng.

Đặt `DRES_EVALUATION_ID` trong `.env` thì bỏ qua hẳn bước dò ACTIVE — cần thiết
khi server có nhiều evaluation ACTIVE cùng lúc.
"""
import json
from typing import Optional

import httpx

from config import settings


class DresError(Exception):
    pass


class DresClient:
    def __init__(self):
        self.base_url = settings.DRES_BASE_URL.rstrip("/")
        self.username = settings.DRES_USERNAME
        self.password = settings.DRES_PASSWORD
        self._session_id = None
        self._evaluation_id = settings.DRES_EVALUATION_ID or None
        self._submitted = set()

    def _login(self) -> str:
        r = httpx.post(
            "%s/api/v2/login" % self.base_url,
            json={"username": self.username, "password": self.password},
            timeout=10,
        )
        if r.status_code != 200:
            raise DresError("DRES login that bai: %s %s" % (r.status_code, r.text))
        session_id = r.json().get("sessionId")
        if not session_id:
            raise DresError("DRES login khong tra ve sessionId")
        return session_id

    def _active_evaluation_id(self, session_id: str) -> str:
        r = httpx.get(
            "%s/api/v2/client/evaluation/list" % self.base_url,
            params={"session": session_id},
            timeout=10,
        )
        if r.status_code != 200:
            raise DresError("DRES lay evaluation that bai: %s %s" % (r.status_code, r.text))
        active = next((e for e in r.json() if e.get("status") == "ACTIVE"), None)
        if active is None:
            raise DresError("Khong co evaluation nao dang ACTIVE")
        return active["id"]

    def _ensure_session(self):
        if self._session_id is None:
            self._session_id = self._login()
            if self._evaluation_id is None:
                self._evaluation_id = self._active_evaluation_id(self._session_id)
        return self._session_id, self._evaluation_id

    def _call(self, method, path: str, **kw):
        """Gọi `/api/v2/{path}{evaluationID}?session=...`; 401 = phiên hết hạn,
        login lại đúng một lần."""
        for _ in range(2):
            session_id, evaluation_id = self._ensure_session()
            r = method("%s/api/v2/%s%s" % (self.base_url, path, evaluation_id), params={"session": session_id}, **kw)
            if r.status_code != 401:
                return r
            self._session_id = None
        return r

    def _post_submit(self, payload: dict) -> dict:
        # BTC cấm nộp trùng kết quả cho cùng một truy vấn. Nhớ trong RAM là đủ:
        # backend chạy một tiến trình nên `ctx.dres` dùng chung cả team; restart
        # thì mất danh sách.
        task = self.current_task()
        key = (self._evaluation_id, task, json.dumps(payload, sort_keys=True))
        if key in self._submitted:
            raise DresError("Da nop dap an nay cho task hien tai roi, khong nop trung")
        r = self._call(httpx.post, "submit/", json=payload, timeout=15)
        # ⚠️ 202 = "đã nhận, CHƯA có phán quyết" (task cần giám khảo chấm tay) —
        # KHÔNG phải lỗi. Trước 2026-09-03 code coi mọi status != 200 là lỗi,
        # nên một submission HỢP LỆ đang chờ chấm bị báo "DRES submit that
        # bai" — người dùng thấy lỗi giả cho một lần nộp đã thành công. DRES
        # OpenAPI (2.0.5): 200/202 cùng trả `SuccessfulSubmissionsStatus`
        # {status, submission, description}; 400/401/404/412 mới là lỗi thật.
        if r.status_code not in (200, 202):
            raise DresError("DRES submit that bai: %s %s" % (r.status_code, r.text))
        self._submitted.add(key)
        return r.json() if r.content else {}

    def submit_kis(self, video_id: str, time_ms: int) -> dict:
        payload = {
            "answerSets": [
                {"answers": [{"mediaItemName": video_id, "start": str(time_ms), "end": str(time_ms)}]}
            ]
        }
        return self._post_submit(payload)

    def submit_qa(self, answer: str, video_id: str, time_ms: int) -> dict:
        """BTC đổi format QA (2026-08-25): `text` mang tiền tố `QA-`, luôn kèm
        video/thời gian — `QA-<ANSWER>-<VIDEO_ID>-<TIME_MS>` (mili-giây).

        UI từng cho nộp answer trơn không kèm frame (`QA-<ANSWER>`); bỏ
        2026-09-03 theo yêu cầu người dùng "qa bây giờ có nộp frame rồi, bỏ
        phần cho nộp không kèm frame đi" — mọi câu Q&A giờ đi qua đúng một
        luồng chọn frame như KIS."""
        text = "QA-%s-%s-%d" % (answer, video_id, time_ms)
        return self._post_submit({"answerSets": [{"answers": [{"text": text}]}]})

    def submit_trake(self, video_id: str, frame_ids: list) -> dict:
        """BTC đổi format TRAKE (2026-08-25): MỘT `answer` duy nhất, không còn
        N `answers` với `start`/`end` từng giai đoạn — `text` là
        `TR-<VIDEO_ID>-<FRAME_ID_1>,<FRAME_ID_2>,...`, dùng `frame_idx` GỐC
        (không quy đổi ms, khác KIS/Q&A)."""
        text = "TR-%s-%s" % (video_id, ",".join(str(f) for f in frame_ids))
        return self._post_submit({"answerSets": [{"answers": [{"text": text}]}]})

    def current_task_info(self) -> dict:
        """Task ĐANG ACTIVE trên DRES — cả `name` lẫn `taskGroup`
        (2026-09-03). `taskGroup` phục vụ tính năng gợi ý định dạng nộp
        (`infer_task_kind()` dưới đây) — DRES tự phân loại `vkis`/`tkis`
        (KIS)/`qaa` (Q&A)/`trake`, không cần đoán qua tên task."""
        r = self._call(httpx.get, "client/evaluation/currentTask/", timeout=10)
        if r.status_code != 200:
            raise DresError("DRES lay task hien tai that bai: %s %s" % (r.status_code, r.text))
        return r.json()

    def current_task(self) -> str:
        """Tên task ĐANG ACTIVE trên DRES (2026-09-03, phục vụ tính năng phán
        quyết — `submission/verdicts.py`). Dùng làm KHOÁ để hiện phán quyết
        chỉ tới khi BTC chuyển sang câu khác: task đổi thì mọi phán quyết của
        task cũ tự biến mất khỏi màn hình, không cần dọn tay."""
        return self.current_task_info()["name"]


def infer_task_kind(task_group: str) -> Optional[str]:
    """Suy `TaskKind` ('kis'/'qa'/'trake') từ `taskGroup` DRES trả về.

    Đo thật trên hai evaluation khác nhau (2026-09-03): `taskGroup` gặp được
    là `vkis`/`tkis` (Visual/Textual KIS) và `qaa` (LSC Question & Answer) và
    `trake` (Temporal Retrieval). Không có danh sách đầy đủ mọi giá trị DRES
    có thể trả — dò theo CHỮ CON (`in`) thay vì khớp chính xác, để không phải
    cập nhật mỗi khi BTC đặt task group tên khác đôi chút. `None` = không nhận
    ra được, UI không gợi ý gì thay vì đoán bừa."""
    g = (task_group or "").lower()
    if "trake" in g:
        return "trake"
    if "qa" in g:
        return "qa"
    if "kis" in g:
        return "kis"
    return None
