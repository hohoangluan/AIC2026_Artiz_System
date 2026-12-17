"""Xuất file nộp đúng định dạng từng loại truy vấn.

    KIS   -> video_id, frame_idx
    Q&A   -> video_id, frame_idx, answer
    TRAKE -> video_id, frame_1, ..., frame_N

Không có dòng tiêu đề: đề chỉ mô tả nội dung từng dòng, thêm header là thêm một
dòng đáp án rác ở vị trí số 1 — nơi chiếm 1/5 tổng điểm.
"""
import csv
import io
from typing import List

from core import vfr_pts


def _submit_frame(it: dict):
    """N001–N100 là VFR: BTC cho nộp pts_ms thay frame_idx (§2026-09-25) cho
    KIS/QA. TRAKE không dùng nhóm này nên không đi qua đây."""
    ms = vfr_pts.pts_ms(it["video_id"], it["frame_idx"])
    return it["frame_idx"] if ms is None else ms


def _csv_field(value) -> str:
    s = str(value)
    if any(c in s for c in ',"\n'):
        s = '"%s"' % s.replace('"', '""')
    return s


def _quoted_answer(value) -> str:
    # Answer luôn quote (khuyến nghị "an toàn nhất" của BTC), khác video_id/
    # frame_idx chỉ quote khi cần — csv.writer không hỗ trợ quoting riêng theo
    # cột trong cùng một dòng nên viết dòng qa thủ công.
    return '"%s"' % str(value).replace('"', '""')


def to_csv(task_type: str, items: List[dict]) -> str:
    buf = io.StringIO()
    # lineterminator cố định để file giống nhau trên mọi máy, không phụ thuộc OS.
    writer = csv.writer(buf, lineterminator="\n")

    for it in items:
        if task_type == "trake":
            writer.writerow([it["video_id"]] + list(it.get("frame_ids") or []))
        elif task_type == "qa":
            buf.write("%s,%s,%s\n" % (
                _csv_field(it["video_id"]),
                _csv_field(_submit_frame(it)),
                _quoted_answer(it.get("answer", "")),
            ))
        else:
            writer.writerow([it["video_id"], _submit_frame(it)])

    return buf.getvalue()
