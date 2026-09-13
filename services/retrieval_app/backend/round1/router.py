"""Route nộp bài vòng sơ tuyển (CSV) — độc lập hoàn toàn với giỏ DRES
(`routers/submission.py`). Gỡ tính năng: xoá thư mục `round1/` + dòng
`include_router` trong `main.py`, không đụng gì khác."""
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from core.context import Context, get_context
from round1 import csv_export
from round1.store import Round1Store

router = APIRouter(prefix="/round1", tags=["round1"])


def _store(ctx: Context = Depends(get_context)) -> Round1Store:
    return Round1Store(ctx.mongo)


class MetaIn(BaseModel):
    name: str
    task: str


class RowIn(BaseModel):
    """Hình dạng dòng phụ thuộc `task` của danh sách — router lọc field theo nó,
    giống cách SubmitItemIn/StageIn gộp field ở routers/submission.py."""

    video_id: str
    frame_idx: Optional[int] = None
    answer: Optional[str] = None
    frame_ids: Optional[List[int]] = None


class AnswerIn(BaseModel):
    answer: str


class ReorderIn(BaseModel):
    new_rank: int


@router.get("/list")
def get_list(user: str, store: Round1Store = Depends(_store)) -> dict:
    return store.get(user)


@router.put("/list")
def set_meta(user: str, body: MetaIn, store: Round1Store = Depends(_store)) -> dict:
    try:
        return store.set_meta(user, body.name, body.task)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.delete("/list")
def clear_list(user: str, store: Round1Store = Depends(_store)) -> dict:
    """Xoá sạch dòng để bắt đầu query kế tiếp."""
    return store.clear(user)


@router.post("/list/rows")
def add_row(user: str, row: RowIn, store: Round1Store = Depends(_store)) -> dict:
    task = store.get(user)["task"]
    if task == "trake":
        if not row.frame_ids:
            raise HTTPException(400, "danh sach dang TRAKE — can ca chuoi frame_ids")
        payload = {"video_id": row.video_id, "frame_ids": row.frame_ids}
    elif row.frame_idx is None:
        raise HTTPException(400, "danh sach dang %s — can frame_idx" % task.upper())
    elif task == "qa":
        payload = {"video_id": row.video_id, "frame_idx": row.frame_idx, "answer": row.answer or ""}
    else:
        payload = {"video_id": row.video_id, "frame_idx": row.frame_idx}

    try:
        doc, duplicate = store.add_row(user, payload)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"list": doc, "duplicate": duplicate}


class BulkRowsIn(BaseModel):
    rows: List[RowIn]


@router.post("/list/rows/bulk")
def add_rows(user: str, body: BulkRowsIn, store: Round1Store = Depends(_store)) -> dict:
    """Đổ nhiều dòng vào các chỗ còn trống — nút "Fill" của UI đưa nguyên danh
    sách kết quả tìm kiếm xuống, store tự bỏ dòng trùng và tự dừng ở 100."""
    task = store.get(user)["task"]
    rows = []
    for r in body.rows:
        if task == "trake":
            if r.frame_ids:
                rows.append({"video_id": r.video_id, "frame_ids": r.frame_ids})
        elif r.frame_idx is not None:
            row = {"video_id": r.video_id, "frame_idx": r.frame_idx}
            if task == "qa":
                row["answer"] = r.answer or ""
            rows.append(row)
    doc, added = store.add_rows(user, rows)
    return {"list": doc, "added": added}


@router.patch("/list/rows/{rank}/answer")
def set_answer(rank: int, user: str, body: AnswerIn, store: Round1Store = Depends(_store)) -> dict:
    return store.update_answer(user, rank, body.answer)


@router.patch("/list/rows/{rank}/answer/spread")
def spread_answer(rank: int, user: str, store: Round1Store = Depends(_store)) -> dict:
    """Lan answer của dòng này sang mọi dòng cùng video_id."""
    try:
        doc, touched = store.spread_answer_to_video(user, rank)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"list": doc, "touched": touched}


@router.patch("/list/answers/fill-empty")
def fill_empty_answers(user: str, store: Round1Store = Depends(_store)) -> dict:
    """Điền mọi dòng còn trống answer bằng answer của dòng số 1."""
    try:
        doc, filled = store.fill_empty_from_top(user)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"list": doc, "filled": filled}


@router.patch("/list/rows/{rank}/reorder")
def reorder_row(rank: int, user: str, body: ReorderIn, store: Round1Store = Depends(_store)) -> dict:
    try:
        return store.reorder(user, rank, body.new_rank)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.delete("/list/rows/{rank}")
def delete_row(rank: int, user: str, store: Round1Store = Depends(_store)) -> dict:
    return store.delete_row(user, rank)


@router.get("/list/csv", response_class=PlainTextResponse)
def export_csv(user: str, store: Round1Store = Depends(_store)) -> PlainTextResponse:
    doc = store.get(user)
    return PlainTextResponse(
        csv_export.list_csv(doc),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="%s.csv"' % doc["name"]},
    )
