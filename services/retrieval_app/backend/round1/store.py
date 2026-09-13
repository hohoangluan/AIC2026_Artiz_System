"""Danh sách nộp vòng sơ tuyển — MỘT danh sách mỗi người, tại một thời điểm.

Cố ý KHÔNG cho giữ nhiều query song song (quyết định 2026-08-20, theo yêu cầu
người dùng "chỉ cho xuất từng query 1, không cho thêm query thứ 2 — đỡ rối và
dễ kiểm soát danh sách"): làm xong một query thì Xuất CSV rồi `clear()` để bắt
đầu query kế. Vì thế cũng không có export zip — người dùng tự gom các file .csv
đã tải vào thư mục `submission/` rồi nén, đúng §5 FORMAT_NOP_BAI_SO_TUYEN.md.

`rank` = thứ tự dòng trong file CSV, 1-indexed và LIÊN TỤC: thêm là append vào
cuối, xoá là dồn lại ngay — người dùng không bao giờ phải gõ số thứ tự.
"""
from typing import List, Tuple

TASKS = ("kis", "qa", "trake")
MAX_ROWS = 100


def _row_key(task: str, row: dict) -> tuple:
    if task == "trake":
        return (row["video_id"], tuple(row["frame_ids"]))
    return (row["video_id"], row.get("frame_idx"))


class Round1Store(object):
    def __init__(self, mongo):
        self.col = mongo.round1

    def get(self, user: str) -> dict:
        doc = self.col.find_one({"_id": user}) or {}
        # Tên mặc định bám theo `task` để không bao giờ lệch hậu tố — BTC đọc
        # hậu tố `-kis`/`-qa`/`-trake` để biết loại truy vấn (§1 FORMAT).
        task = doc.get("task") or "kis"
        return {
            "name": doc.get("name") or ("query-p1-1-%s" % task),
            "task": task,
            "rows": doc.get("rows") or [],
        }

    def _save(self, user: str, doc: dict) -> dict:
        self.col.update_one({"_id": user}, {"$set": doc}, upsert=True)
        return self.get(user)

    def set_meta(self, user: str, name: str, task: str) -> dict:
        """Đặt tên file CSV + loại truy vấn. Đổi `task` thì xoá sạch dòng cũ —
        hình dạng dòng của kis/qa (`frame_idx`) và trake (`frame_ids`) khác nhau,
        giữ lại là xuất ra file sai định dạng."""
        if task not in TASKS:
            raise ValueError("task phai thuoc %s" % (TASKS,))
        doc = self.get(user)
        new = {"name": name, "task": task}
        if doc["task"] != task:
            new["rows"] = []
        return self._save(user, new)

    def add_row(self, user: str, row: dict) -> Tuple[dict, bool]:
        """Append vào cuối, rank tự tăng. Trùng (video_id + frame) -> no-op,
        trả duplicate=True: bấm nhầm hai lần không tạo hai dòng giống nhau."""
        doc = self.get(user)
        rows: List[dict] = doc["rows"]
        if len(rows) >= MAX_ROWS:
            raise ValueError("Danh sach da du %d dong" % MAX_ROWS)
        key = _row_key(doc["task"], row)
        if any(_row_key(doc["task"], r) == key for r in rows):
            return doc, True
        new_row = dict(row)
        new_row["rank"] = len(rows) + 1
        return self._save(user, {"rows": rows + [new_row]}), False

    def add_rows(self, user: str, rows: List[dict]) -> Tuple[dict, int]:
        """Append NHIỀU dòng một lần, giữ nguyên thứ tự đưa vào — dùng cho nút
        "Fill" đổ kết quả tìm kiếm vào các chỗ còn trống.

        Bỏ qua (không lỗi) dòng trùng và mọi dòng vượt quá `MAX_ROWS`: nơi gọi
        đưa nguyên danh sách kết quả xuống, việc cắt cho vừa 100 chỗ là việc của
        store chứ không bắt UI tự tính. Trả về số dòng THẬT SỰ thêm được.
        """
        doc = self.get(user)
        task, out = doc["task"], list(doc["rows"])
        seen = {_row_key(task, r) for r in out}
        for row in rows:
            if len(out) >= MAX_ROWS:
                break
            key = _row_key(task, row)
            if key in seen:
                continue
            seen.add(key)
            new_row = dict(row)
            new_row["rank"] = len(out) + 1
            out.append(new_row)
        added = len(out) - len(doc["rows"])
        return (self._save(user, {"rows": out}) if added else doc), added

    def update_answer(self, user: str, rank: int, answer: str) -> dict:
        rows = self.get(user)["rows"]
        for r in rows:
            if r["rank"] == rank:
                r["answer"] = answer
        return self._save(user, {"rows": rows})

    def spread_answer_to_video(self, user: str, rank: int) -> Tuple[dict, int]:
        """Chép answer của dòng `rank` sang MỌI dòng cùng `video_id` (ghi đè).

        Các candidate cùng một video thường là cùng một cảnh nên cùng một đáp
        án — gõ một lần rồi lan ra rẻ hơn hẳn gõ lại từng dòng. Ghi đè chứ
        không chỉ điền chỗ trống: đây là thao tác người dùng chủ động bấm trên
        ĐÚNG một dòng, ý định là "đáp án của cả video này là đây".
        """
        rows = self.get(user)["rows"]
        src = next((r for r in rows if r["rank"] == rank), None)
        if src is None:
            raise ValueError("Khong tim thay dong rank=%d" % rank)
        answer = src.get("answer") or ""
        touched = [r for r in rows if r["video_id"] == src["video_id"] and r["rank"] != rank]
        for r in touched:
            r["answer"] = answer
        return (self._save(user, {"rows": rows}) if touched else self.get(user)), len(touched)

    def fill_empty_from_top(self, user: str) -> Tuple[dict, int]:
        """Điền mọi dòng còn TRỐNG answer bằng answer của dòng số 1.

        Answer rỗng bị chấm 0 kể cả khi đúng video+frame (§2.2 đề) — để trống
        là tự vứt dòng đó. Dòng 1 là phỏng đoán tốt nhất đang có nên dùng nó
        cho phần đuôi, chỗ chỉ còn ảnh hưởng R@50/R@100.
        """
        rows = self.get(user)["rows"]
        top = next((r for r in rows if r["rank"] == 1), None)
        answer = (top or {}).get("answer") or ""
        # `.strip()` CHỈ để hỏi "có rỗng không", không phải để lấy giá trị chép
        # đi: đề nói khoảng trắng đầu/cuối được giữ nguyên, nên chép bản đã trim
        # sẽ khiến dòng 1 và các dòng được điền mang hai chuỗi KHÁC nhau.
        if not answer.strip():
            raise ValueError("Dong 1 chua co answer de lay lam mau")
        empty = [r for r in rows if not (r.get("answer") or "").strip()]
        for r in empty:
            r["answer"] = answer
        return (self._save(user, {"rows": rows}) if empty else self.get(user)), len(empty)

    def delete_row(self, user: str, rank: int) -> dict:
        rows = [r for r in self.get(user)["rows"] if r["rank"] != rank]
        for i, r in enumerate(rows, start=1):
            r["rank"] = i
        return self._save(user, {"rows": rows})

    def reorder(self, user: str, rank: int, new_rank: int) -> dict:
        rows = sorted(self.get(user)["rows"], key=lambda r: r["rank"])
        idx = next((i for i, r in enumerate(rows) if r["rank"] == rank), None)
        if idx is None:
            raise ValueError("Khong tim thay dong rank=%d" % rank)
        rows.insert(max(0, min(len(rows) - 1, new_rank - 1)), rows.pop(idx))
        for i, r in enumerate(rows, start=1):
            r["rank"] = i
        return self._save(user, {"rows": rows})

    def clear(self, user: str) -> dict:
        """Xoá sạch dòng để bắt đầu query kế — giữ nguyên name/task."""
        return self._save(user, {"rows": []})
