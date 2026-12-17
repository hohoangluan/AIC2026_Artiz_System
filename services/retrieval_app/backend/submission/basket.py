"""Giỏ đáp án.

⚠️ **KIS/Q&A đổi sang danh sách nhiều ứng viên (2026-08-20)**, đảo lại quyết
định 2026-08-09 ("mỗi qid chỉ giữ đúng một đáp án"). Field Mongo `items`
(list, chỉ kis/qa dùng) thay cho `item` đơn ở nhánh này — mỗi ứng viên nộp
được RIÊNG LẺ qua `POST /basket/{qid}/submit-item`, không có bước "đặt làm
đáp án" trung gian. Lý do đảo: quyết định 2026-08-09 giải quyết việc NHIỀU
NGƯỜI DÙNG CHUNG một giỏ ghi đè nhau — vấn đề đó đã hết từ khi giỏ tách theo
người dùng (2026-08-12, xem dưới), nên lý do giữ "đúng 1 đáp án" không còn.
Giữ nhiều ứng viên giờ đúng ra là để một người còn được thử nộp nhiều lần cho
cùng một câu hỏi.

⚠️ **TRAKE đổi THEO (2026-09-15), cùng lý do trên** — người dùng chỉ ra: "nhiều
người mỗi người nộp 1 trake video khác nhau được (giỏ tách theo user), vậy sao
một người lại không được giữ nhiều chuỗi TRAKE khác nhau". Field `item` (một
chuỗi duy nhất) đổi thành `chains` (list) — mỗi phần tử `{video_id, frame_ids,
submitted?}` y hệt `item` cũ, chỉ khác giờ có NHIỀU cái song song, để một người
giữ lại vài chuỗi đang nghi ngờ, so sánh rồi mới nộp đúng cái cần. Mọi thao
tác cũ (set_stage/reveal_next_stage/remove_stage/mark_chain_submitted) đều
thêm tham số `chain_idx` để biết sửa đúng chuỗi nào trong danh sách — xem các
hàm `*_chain_stage`/`add_chain`/`remove_chain` bên dưới.

`get()` tự nâng cấp doc CŨ (còn field `item` đơn, chưa có `chains`) thành
`chains=[item]` khi đọc — dữ liệu thật đang có (giỏ của user khác lúc đổi) không
bị mất, chỉ đổi hình dạng đọc ra. Ghi thì luôn ghi field `chains` mới, không bao
giờ ghi lại `item`.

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
import time

from config import settings
from core.stores.mongo import MongoStore


class Basket(object):
    def __init__(self, mongo: MongoStore):
        self.col = mongo.baskets

    def get(self, query_id: str) -> dict:
        """Luôn trả về doc đủ khoá — doc trong DB có thể thiếu field vì các
        thao tác upsert chỉ ghi một phần (ví dụ set_task_type). Doc CŨ còn
        field `item` đơn (chưa có `chains`) được nâng cấp NGAY LÚC ĐỌC thành
        `chains=[item]` — không cần script migrate riêng, không mất dữ liệu
        thật đang có."""
        doc = self.col.find_one({"_id": query_id}) or {}
        chains = doc.get("chains")
        if chains is None:
            legacy_item = doc.get("item")
            chains = [legacy_item] if legacy_item else []
        return {
            "_id": query_id,
            "task_type": doc.get("task_type", "kis"),
            "chains": chains,
            "items": doc.get("items") or [],
        }

    def set_task_type(self, query_id: str, task_type: str) -> dict:
        """Đổi ĐỊNH DẠNG NỘP đang active — KHÔNG xoá `chains`/`items` (đảo
        2026-08-21 quyết định cũ "đổi task xoá sạch cả hai").

        `chains` (trake) và `items` (kis/qa) là hai trường Mongo tách biệt,
        không hề đụng hình dạng lẫn nhau — xoá khi đổi qua lại chỉ có ý nghĩa
        PHÒNG THỦ (tránh dữ liệu "chờ chực" sai định dạng), không phải bắt
        buộc kỹ thuật, và trở nên đắt hơn lợi ích từ khi team-strip (UI) đọc
        CẢ hai trường bất kể `task_type` hiện tại — một user có thể vừa giữ
        vài chuỗi TRAKE vừa giữ vài ứng viên KIS/QA cùng lúc, đổi qua lại giữa
        hai định dạng để nộp không còn nên mất dữ liệu đã chọn ở dạng kia.
        `submit-dres` (chỉ TRAKE) và các route kis/qa vẫn tự chặn đúng theo
        `task_type` hiện tại như cũ, không đọc nhầm hình dạng. Panel Sơ tuyển
        (CSV, `round1/store.py::set_meta`) KHÔNG áp dụng — `rows` ở đó là MỘT
        danh sách phẳng không tự mang theo hình dạng của từng dòng, trộn hai
        định dạng ở đó ra file hỏng thật, nên vẫn xoá + hỏi xác nhận như cũ."""
        self.col.update_one({"_id": query_id}, {"$set": {"task_type": task_type}}, upsert=True)
        return self.get(query_id)

    def add_item(self, query_id: str, video_id: str, frame_idx: int) -> dict:
        """KIS/Q&A: thêm một ứng viên vào danh sách, bỏ qua nếu đã có sẵn đúng
        (video_id, frame_idx) đó — bấm ⚡ hai lần trên cùng một frame không tạo
        hai dòng trùng. `added_at` (epoch giây, 2026-09-15) để team-strip sắp
        được theo THỜI GIAN thật thay vì theo thứ tự user."""
        doc = self.get(query_id)
        items = doc["items"]
        if not any(it["video_id"] == video_id and it["frame_idx"] == frame_idx for it in items):
            items = items + [{"video_id": video_id, "frame_idx": frame_idx, "added_at": time.time()}]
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

    # ── TRAKE: nhiều chuỗi song song (`chains`) ──────────────────────────

    def add_chain(self, query_id: str, video_id: str, frame_ids: list) -> dict:
        """TRAKE: thêm MỘT chuỗi mới vào danh sách — KHÔNG thay hẳn như
        `set_stages` cũ (đã xoá). Cho phép giữ song song nhiều chuỗi "đang
        nghi ngờ" để so sánh trước khi nộp, giống `items` của kis/qa. Bỏ qua
        nếu đã có sẵn đúng (video_id, frame_ids) y hệt (bấm ⚡ Vào giỏ hai lần
        trên cùng một chuỗi không tạo bản trùng). `added_at` (epoch giây,
        2026-09-15) để team-strip sắp được theo THỜI GIAN thật thay vì theo
        thứ tự user."""
        doc = self.get(query_id)
        chains = doc["chains"]
        new_chain = {"video_id": video_id, "frame_ids": list(frame_ids), "added_at": time.time()}
        if not any(
            c.get("video_id") == video_id and c.get("frame_ids") == new_chain["frame_ids"]
            for c in chains
        ):
            chains = chains + [new_chain]
            self.col.update_one(
                {"_id": query_id}, {"$set": {"chains": chains, "task_type": "trake"}}, upsert=True
            )
        return self.get(query_id)

    def remove_chain(self, query_id: str, chain_idx: int) -> dict:
        """TRAKE: bỏ hẳn MỘT chuỗi khỏi danh sách, giữ nguyên các chuỗi khác."""
        doc = self.get(query_id)
        chains = [c for i, c in enumerate(doc["chains"]) if i != chain_idx]
        self.col.update_one({"_id": query_id}, {"$set": {"chains": chains}}, upsert=True)
        return self.get(query_id)

    def mark_chain_submitted(self, query_id: str, chain_idx: int) -> dict:
        """TRAKE: đánh dấu MỘT chuỗi đã nộp, GIỮ nguyên trong danh sách — xem
        `mark_item_submitted`. Mọi thao tác sửa chuỗi đó (`set_chain_stage`,
        `remove_chain_stage`) làm rụng cờ này: chuỗi đã khác thì nó không còn
        là chuỗi đã nộp nữa. Các chuỗi khác trong danh sách không bị ảnh
        hưởng."""
        doc = self.get(query_id)
        chains = doc["chains"]
        if 0 <= chain_idx < len(chains):
            chains = list(chains)
            chains[chain_idx] = dict(chains[chain_idx], submitted=True)
            self.col.update_one({"_id": query_id}, {"$set": {"chains": chains}}, upsert=True)
        return self.get(query_id)

    def set_chain_stage(self, query_id: str, chain_idx: int, stage: int, video_id: str, frame_idx: int) -> dict:
        """TRAKE: gán frame cho đúng một giai đoạn của chuỗi thứ `chain_idx`
        trong danh sách (0-based, cả hai chỉ số). No-op nếu `chain_idx` không
        tồn tại — chuỗi phải được tạo trước qua `add_chain`.

        Đổi sang video khác thì các giai đoạn đã chọn trước đó CỦA CHÍNH
        CHUỖI NÀY bị xoá sạch (không đụng các chuỗi khác trong danh sách) —
        TRAKE chỉ tính điểm khi cả chuỗi nằm trên MỘT video (§9.4 của đề); giữ
        lại giai đoạn thuộc video cũ chỉ tạo ra một chuỗi chắc chắn sai.
        """
        doc = self.get(query_id)
        chains = doc["chains"]
        if not (0 <= chain_idx < len(chains)):
            return doc
        chain = chains[chain_idx]
        if chain.get("video_id") != video_id:
            chain = {"video_id": video_id, "frame_ids": []}
        frame_ids = list(chain.get("frame_ids") or [])
        while len(frame_ids) <= stage:
            frame_ids.append(None)
        frame_ids[stage] = frame_idx
        chain["frame_ids"] = frame_ids
        chain.pop("submitted", None)
        chains = list(chains)
        chains[chain_idx] = chain
        # Ép task_type='trake' cùng lúc: chain hình dạng frame_ids chỉ hợp lệ
        # dưới task_type trake — không ép thì validate() đọc nhầm nhánh kis/qa.
        self.col.update_one(
            {"_id": query_id}, {"$set": {"chains": chains, "task_type": "trake"}}, upsert=True
        )
        return self.get(query_id)

    def reveal_chain_stage(self, query_id: str, chain_idx: int) -> dict:
        """TRAKE: mở thêm MỘT ô trống ở cuối chuỗi thứ `chain_idx` (chưa chọn
        frame) để cả team cùng thấy — chỉ thêm một `None` vào cuối
        `frame_ids`, không tự chọn frame nào. No-op nếu `chain_idx` không tồn
        tại hoặc đã chạm trần `settings.TRAKE_SLOTS`.

        Đây LÀ cách duy nhất một ô trống "đang mở để chọn thêm" được lưu lại
        và đồng bộ cho cả team — không có field riêng nào khác, tận dụng luôn
        `frame_ids` (đuôi `None` vốn đã vô hại với `validate.trim_tail()`).
        """
        doc = self.get(query_id)
        chains = doc["chains"]
        if not (0 <= chain_idx < len(chains)):
            return doc
        chain = chains[chain_idx]
        frame_ids = list(chain.get("frame_ids") or [])
        if len(frame_ids) >= settings.TRAKE_SLOTS:
            return doc
        frame_ids.append(None)
        chain = dict(chain, frame_ids=frame_ids)
        chains = list(chains)
        chains[chain_idx] = chain
        self.col.update_one({"_id": query_id}, {"$set": {"chains": chains}}, upsert=True)
        return self.get(query_id)

    def remove_chain_stage(self, query_id: str, chain_idx: int, stage: int) -> dict:
        """Xoá riêng frame của một giai đoạn trong chuỗi thứ `chain_idx`, giữ
        nguyên các giai đoạn khác của CHÍNH chuỗi đó và mọi chuỗi khác."""
        doc = self.get(query_id)
        chains = doc["chains"]
        if not (0 <= chain_idx < len(chains)):
            return doc
        chain = chains[chain_idx]
        frame_ids = list(chain.get("frame_ids") or [])
        if 0 <= stage < len(frame_ids):
            frame_ids[stage] = None
            chain = dict(chain, frame_ids=frame_ids)
            chain.pop("submitted", None)
            chains = list(chains)
            chains[chain_idx] = chain
            self.col.update_one({"_id": query_id}, {"$set": {"chains": chains}}, upsert=True)
        return self.get(query_id)

    def clear(self, query_id: str) -> dict:
        """Xoá sạch đáp án hiện tại — cả `chains` (trake) lẫn `items` (kis/qa),
        dùng chung cho mọi task_type. Cũng dọn luôn field `item` cũ (đơn) nếu
        doc còn sót từ trước lần nâng cấp lên `chains`."""
        self.col.update_one(
            {"_id": query_id},
            {"$set": {"chains": [], "items": []}, "$unset": {"item": ""}},
            upsert=True,
        )
        return self.get(query_id)
