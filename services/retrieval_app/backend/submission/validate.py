"""Kiểm tra đáp án trước khi xuất file nộp.

Đây là chốt chặn cuối theo §10 của đề. Mọi lỗi ở đây đều là lỗi câm: file vẫn
xuất ra bình thường, chỉ là bị chấm 0 điểm. Nên thà chặn ở đây còn hơn phát hiện
sau khi nộp.
"""
from typing import List, Optional

from core.stores.mongo import MongoStore

TASK_TYPES = ("kis", "qa", "trake")


class Issue(object):
    """Một vấn đề tìm thấy. blocking=True thì không cho xuất file."""

    def __init__(self, row: Optional[int], message: str, blocking: bool = True):
        self.row = row
        self.message = message
        self.blocking = blocking

    def __repr__(self):
        tag = "LOI" if self.blocking else "CANH BAO"
        where = "dong %d" % self.row if self.row is not None else "tong the"
        return "[%s] %s: %s" % (tag, where, self.message)


def validate(
    task_type: str,
    item: Optional[dict],
    mongo: Optional[MongoStore] = None,
    n_stages: Optional[int] = None,
) -> List[Issue]:
    """item: {video_id, frame_idx, answer?} (kis/qa) hoặc {video_id, frame_ids}
    (trake, frame_ids có thể chứa None ở giai đoạn chưa chọn). None = giỏ rỗng.

    Q&A từng nộp được bằng answer TRƠN, không cần frame — bỏ 2026-09-03 (yêu
    cầu người dùng "qa bây giờ có nộp frame rồi"), giờ đi chung đúng một nhánh
    với KIS: `video_id`/`frame_idx` luôn bắt buộc."""
    if task_type not in TASK_TYPES:
        return [Issue(None, "task_type khong hop le: %r" % task_type)]

    if item is None:
        return [Issue(None, "Gio dap an rong")]

    vid = item.get("video_id")
    if not vid:
        return [Issue(None, "thieu video_id")]

    issues: List[Issue] = []

    if task_type == "trake":
        frames = trim_tail(item.get("frame_ids") or [])
        if not frames:
            return [Issue(None, "chua chon giai doan nao")]
        # Ngắn hơn N là hợp lệ (giai đoạn cuối để trống), chỉ thừa mới sai.
        if n_stages is not None and len(frames) > n_stages:
            issues.append(Issue(None, "co %d frame, chi co %d giai doan" % (len(frames), n_stages)))
        filled = [f for f in frames if f is not None]
        if len(filled) != len(frames):
            issues.append(Issue(None, "con giai doan trong o giua chuoi"))
        if any(f < 0 for f in filled):
            issues.append(Issue(None, "frame_idx am"))
        if len(set(filled)) != len(filled):
            issues.append(
                Issue(None, "dung lai cung mot frame cho nhieu giai doan", blocking=False)
            )
        check_frames = filled
    else:
        fidx = item.get("frame_idx")
        if fidx is None or fidx < 0:
            return [Issue(None, "frame_idx thieu hoac am")]
        if task_type == "qa" and not (item.get("answer") or "").strip():
            issues.append(Issue(None, "answer rong"))
        check_frames = [fidx]

    # Đối chiếu với dữ liệu thật: frame_idx phải vượt quá chỉ số keyframe.
    # Đây là cách bắt lỗi §9.1 (nộp nhầm chỉ số keyframe thay vì frame gốc).
    if mongo is not None:
        v = mongo.get_video(vid)
        if v is None:
            issues.append(Issue(None, "video_id %r khong co trong DB" % vid))
            return issues
        for f in check_frames:
            if mongo.frames.count_documents({"video_id": vid, "frame_idx": f}, limit=1):
                continue
            # Không khớp keyframe nào là chuyện bình thường (frame nội suy từ
            # video gốc), chỉ cảnh báo. Nhưng nếu nó nhỏ hơn số keyframe của
            # video thì rất đáng ngờ là đã nộp nhầm chỉ số keyframe.
            n_kf = v.get("num_keyframes") or 0
            if n_kf and f < n_kf:
                issues.append(
                    Issue(
                        None,
                        "frame_idx=%d nho hon so keyframe (%d) cua %s — "
                        "co the da nop nham chi so keyframe" % (f, n_kf, vid),
                        blocking=False,
                    )
                )

    return issues


def trim_tail(frame_ids: list) -> list:
    """Giai đoạn trống ở CUỐI chuỗi chỉ là slot UI chưa điền, không phải lỗi."""
    ids = list(frame_ids)
    while ids and ids[-1] is None:
        ids.pop()
    return ids


def blocking(issues: List[Issue]) -> List[Issue]:
    return [i for i in issues if i.blocking]
