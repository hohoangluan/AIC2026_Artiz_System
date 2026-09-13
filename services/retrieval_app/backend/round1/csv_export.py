"""Xuất CSV vòng sơ tuyển — đúng FORMAT_NOP_BAI_SO_TUYEN.md §2.

Tái dùng `submission.export.to_csv` (đã đúng format 3 loại) thay vì viết lại:
`rows` của round1 chỉ thêm khoá "rank" mà writer không đọc tới.

Quy tắc quote của đề, `csv.writer` lo đúng hết TRỪ một ca (xem `_normalize_cr`):
  - answer đơn giản (`5`, `Năm người`) → KHÔNG quote
  - có `,` / `"` / xuống dòng        → BẮT BUỘC quote, `"` escape thành `""`
  - khoảng trắng đầu/cuối             → giữ nguyên, KHÔNG trim

Không có export zip: mỗi lần chỉ làm MỘT query (xem store.py), người dùng tự gom
các file .csv đã tải vào `submission/` rồi nén.
"""
from submission.export import to_csv


def _normalize_cr(answer: str) -> str:
    """Đổi `\\r\\n` và `\\r` đơn độc thành `\\n`.

    ⚠️ Không làm bước này thì FILE NỘP HỎNG, không chỉ xấu: `csv.writer` chỉ tự
    quote khi field chứa ký tự có trong `lineterminator`, mà `to_csv` đặt
    `lineterminator="\\n"` — nên một `\\r` đơn độc KHÔNG kích hoạt quote và lọt
    ra file dưới dạng dấu ngắt dòng TRẦN giữa một field. Trình phân tích CSV của
    BTC đọc vào sẽ tách đôi dòng đó, làm lệch **toàn bộ** các dòng sau nó — hỏng
    cả file chứ không mất mỗi một dòng.

    Đổi sang `\\n` chứ không xoá: nội dung người dùng thấy không đổi (cả hai đều
    là một lần xuống dòng), mà `\\n` thì writer quote đúng. `\\r` gần như luôn là
    dấu vết dán từ Word/Excel chứ không phải chữ người dùng cố ý gõ.
    """
    return answer.replace("\r\n", "\n").replace("\r", "\n")


def list_csv(doc: dict) -> str:
    rows = doc["rows"]
    if doc["task"] == "qa":
        rows = [dict(r, answer=_normalize_cr(r.get("answer") or "")) for r in rows]
    return to_csv(doc["task"], rows)
