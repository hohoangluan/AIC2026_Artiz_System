"""Giỏ đáp án.

⚠️ **KIS/Q&A đổi sang danh sách nhiều ứng viên (2026-08-20)**, đảo lại quyết
định 2026-08-09 ("mỗi qid chỉ giữ đúng một đáp án"). Field Mongo `items`
(list, chỉ kis/qa dùng) thay cho `item` đơn ở nhánh này — mỗi ứng viên nộp
được RIÊNG LẺ qua `POST /basket/{qid}/submit-item`, không có bước "đặt làm
đáp án" trung gian. Lý do đảo: quyết định 2026-08-09 giải quyết việc NHIỀU
NGƯỜI DÙNG CHUNG một giỏ ghi đè nhau — vấn đề đó đã hết từ khi giỏ tách theo
người dùng (2026-08-12, xem dưới), nên lý do giữ "đúng 1 đáp án" không còn.
Giữ nhiều ứng viên giờ đúng ra là để một người còn được thử nộp nhiều lần cho
cùng một câu hỏi. TRAKE KHÔNG đổi: mỗi giai đoạn vẫn đúng một vị trí trong
`item.frame_ids`, sửa/xoá riêng từng vị trí mà không đụng các giai đoạn khác.

⚠️ **Giỏ tách theo NGƯỜI DÙNG từ 2026-08-12.** `query_id` mà UI gửi xuống chính
là TÊN NGƯỜI DÙNG (tới 2026-08-13 còn ghép thêm một ô "Query ID" gõ tay thành
`"<user>:<qid>"`, đã bỏ vì DRES không nhận id câu hỏi nào — xem `dres.py`);
backend không quan tâm, nó chỉ coi cả chuỗi đó là khoá. Trước đó khoá chỉ là
`qid`, mà UI mặc định `qid='q1'` cho mọi người — 5 người dùng chung một doc
Mongo và ghi đè nhau. Ba đường hỏng đã đo được:
`set_task_type` khác task thì xoá `item` của người khác; `set()` là `$set` nên
người sau đè người trước; và `submit-dres` xong gọi `clear()` làm trống giỏ của
cả nhóm.

Trạng thái vẫn ở Mongo chứ không ở trình duyệt: sống qua F5, và người ngồi cạnh
tra được giỏ của nhau khi cần (`GET /basket/<user>:<qid>`).
"""
from core.stores.mongo import MongoStore


class Basket(object):
    def __init__(self, mongo: MongoStore):
        self.col = mongo.baskets

    def get(self, query_id: str) -> dict:
        """Luôn trả về doc đủ khoá — doc trong DB có thể thiếu "item"/"items" vì
        các thao tác upsert chỉ ghi một phần (ví dụ set_task_type)."""
        doc = self.col.find_one({"_id": query_id}) or {}
        return {
            "_id": query_id,
            "task_type": doc.get("task_type", "kis"),
            "item": doc.get("item"),
            "items": doc.get("items") or [],
        }

    def set_task_type(self, query_id: str, task_type: str) -> dict:
        """Đổi ĐỊNH DẠNG NỘP đang active — KHÔNG xoá `item`/`items` (đảo
        2026-08-21 quyết định cũ "đổi task xoá sạch cả hai").

        `item` (trake) và `items` (kis/qa) là hai trường Mongo tách biệt, không
        hề đụng hình dạng lẫn nhau — xoá khi đổi qua lại chỉ có ý nghĩa PHÒNG
        THỦ (tránh dữ liệu "chờ chực" sai định dạng), không phải bắt buộc kỹ
        thuật, và trở nên đắt hơn lợi ích từ khi team-strip (UI) đọc CẢ hai
        trường bất kể `task_type` hiện tại — một user có thể vừa giữ một chuỗi
        TRAKE vừa giữ vài ứng viên KIS/QA cùng lúc, đổi qua lại giữa hai định
        dạng để nộp không còn nên mất dữ liệu đã chọn ở dạng kia. `submit-dres`
        (chỉ TRAKE) và các route kis/qa vẫn tự chặn đúng theo `task_type` hiện
        tại như cũ, không đọc nhầm hình dạng. Panel Sơ tuyển (CSV,
        `round1/store.py::set_meta`) KHÔNG áp dụng — `rows` ở đó là MỘT danh
        sách phẳng không tự mang theo hình dạng của từng dòng, trộn hai định
        dạng ở đó ra file hỏng thật, nên vẫn xoá + hỏi xác nhận như cũ."""
        self.col.update_one({"_id": query_id}, {"$set": {"task_type": task_type}}, upsert=True)
        return self.get(query_id)

    def add_item(self, query_id: str, video_id: str, frame_idx: int) -> dict:
        """KIS/Q&A: thêm một ứng viên vào danh sách, bỏ qua nếu đã có sẵn đúng
        (video_id, frame_idx) đó — bấm ⚡ hai lần trên cùng một frame không tạo
        hai dòng trùng."""
        doc = self.get(query_id)
        items = doc["items"]
        if not any(it["video_id"] == video_id and it["frame_idx"] == frame_idx for it in items):
            items = items + [{"video_id": video_id, "frame_idx": frame_idx}]
            self.col.update_one({"_id": query_id}, {"$set": {"items": items}}, upsert=True)
        return self.get(query_id)

    def remove_item(self, query_id: str, video_id: str, frame_idx: int) -> dict:
        """KIS/Q&A: bỏ đúng một ứng viên khỏi danh sách, giữ nguyên các ứng
        viên khác. No-op nếu không có (ví dụ đường nộp nhanh bỏ qua giỏ)."""
        doc = self.get(query_id)
        items = [
            it
            for it in doc["items"]
            if not (it["video_id"] == video_id and it["frame_idx"] == frame_idx)
        ]
        self.col.update_one({"_id": query_id}, {"$set": {"items": items}}, upsert=True)
        return self.get(query_id)

    def mark_item_submitted(self, query_id: str, video_id: str, frame_idx: int) -> dict:
        """KIS/Q&A: đánh dấu một ứng viên đã nộp, GIỮ nguyên trong danh sách.

        Thay cho `remove_item` ở đường nộp (2026-09-03, theo yêu cầu "sau khi
        nộp không xoá trên hàng chờ"): giỏ giờ là nhật ký những gì đã thử cho
        câu hỏi này, không phải hàng chờ tự dọn. Nộp lại chính frame đó vẫn
        hợp lệ (DRES nhận nhiều lần) nên cờ này chỉ để MẮT phân biệt, không
        chặn đường nào.

        No-op nếu frame không nằm trong giỏ — đường 🚀 nộp nhanh ở lưới kết quả
        bỏ qua giỏ hoàn toàn, và nó KHÔNG tự thêm vào đây.
        """
        doc = self.get(query_id)
        items = [
            dict(it, submitted=True)
            if it["video_id"] == video_id and it["frame_idx"] == frame_idx
            else it
            for it in doc["items"]
        ]
        self.col.update_one({"_id": query_id}, {"$set": {"items": items}}, upsert=True)
        return self.get(query_id)

    def mark_chain_submitted(self, query_id: str) -> dict:
        """TRAKE: đánh dấu chuỗi đã nộp, GIỮ nguyên item — xem
        `mark_item_submitted`. Mọi thao tác sửa chuỗi (`set_stage`,
        `set_stages`, `remove_stage`) làm rụng cờ này: chuỗi đã khác thì nó
        không còn là chuỗi đã nộp nữa."""
        doc = self.get(query_id)
        item = doc["item"]
        if item:
            self.col.update_one(
                {"_id": query_id}, {"$set": {"item": dict(item, submitted=True)}}, upsert=True
            )
        return self.get(query_id)

    def set_stage(self, query_id: str, stage: int, video_id: str, frame_idx: int) -> dict:
        """TRAKE: gán frame cho đúng một giai đoạn (0-based).

        Đổi sang video khác thì các giai đoạn đã chọn trước đó bị xoá sạch —
        TRAKE chỉ tính điểm khi cả chuỗi nằm trên MỘT video (§9.4 của đề); giữ
        lại giai đoạn thuộc video cũ chỉ tạo ra một chuỗi chắc chắn sai.
        """
        doc = self.get(query_id)
        item = doc["item"]
        if not item or item.get("video_id") != video_id:
            item = {"video_id": video_id, "frame_ids": []}
        frame_ids = list(item.get("frame_ids") or [])
        while len(frame_ids) <= stage:
            frame_ids.append(None)
        frame_ids[stage] = frame_idx
        item["frame_ids"] = frame_ids
        item.pop("submitted", None)
        # Ép task_type='trake' cùng lúc: item hình dạng frame_ids chỉ hợp lệ dưới
        # task_type trake. UI có thể gọi cái này lúc "Nộp theo" đang là kis/qa
        # (kết quả chain không tự đổi lựa chọn đó) — không ép thì validate() đọc
        # nhầm nhánh kis/qa, tìm frame_idx không thấy, chặn submit-dres mãi.
        self.col.update_one(
            {"_id": query_id}, {"$set": {"item": item, "task_type": "trake"}}, upsert=True
        )
        return self.get(query_id)

    def set_stages(self, query_id: str, video_id: str, frame_ids: list) -> dict:
        """TRAKE: đặt CẢ chuỗi trong một lần, thay hẳn đáp án hiện tại.

        Có riêng thao tác này thay vì để nơi gọi lặp `set_stage`: một chuỗi N
        giai đoạn tốn N+1 lượt đi-về DB (và N+1 request từ UI), mà chuỗi lấy
        thẳng từ kết quả chain-search luôn là nguyên khối. Thay hẳn cũng xoá
        được giai đoạn thừa khi chuỗi mới ngắn hơn chuỗi cũ.
        """
        item = {"video_id": video_id, "frame_ids": list(frame_ids)}
        # Ép task_type='trake' cùng lúc — xem lý do ở `set_stage` phía trên.
        self.col.update_one(
            {"_id": query_id}, {"$set": {"item": item, "task_type": "trake"}}, upsert=True
        )
        return self.get(query_id)

    def remove_stage(self, query_id: str, stage: int) -> dict:
        """Xoá riêng frame của một giai đoạn, giữ nguyên các giai đoạn khác."""
        doc = self.get(query_id)
        item = doc["item"]
        frame_ids = list((item or {}).get("frame_ids") or [])
        if item and 0 <= stage < len(frame_ids):
            frame_ids[stage] = None
            item["frame_ids"] = frame_ids
            item.pop("submitted", None)
            self.col.update_one({"_id": query_id}, {"$set": {"item": item}}, upsert=True)
        return self.get(query_id)

    def clear(self, query_id: str) -> dict:
        """Xoá sạch đáp án hiện tại — cả `item` (trake) lẫn `items` (kis/qa),
        dùng chung cho mọi task_type."""
        self.col.update_one(
            {"_id": query_id}, {"$set": {"item": None, "items": []}}, upsert=True
        )
        return self.get(query_id)
