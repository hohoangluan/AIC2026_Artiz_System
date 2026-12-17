"""Route cho giỏ đáp án và xuất file nộp."""
from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from config import settings
from core import vfr_pts, ws_hub
from core.context import Context, get_context
from submission import export, validate
from submission.basket import Basket
from submission.dres import DresError, infer_task_kind
from submission.verdicts import Verdicts

router = APIRouter(prefix="/basket", tags=["submission"])


class AddItemIn(BaseModel):
    """KIS/Q&A: thêm một ứng viên vào giỏ."""

    video_id: str
    frame_idx: int


class SubmitItemIn(BaseModel):
    """KIS/Q&A: nộp thẳng một frame lên DRES — không cần frame đó đã ở trong
    giỏ hay chưa (đường nộp nhanh bỏ qua giỏ hoàn toàn). `video_id`/`frame_idx`
    luôn bắt buộc — Q&A nộp answer trơn không kèm frame đã bỏ 2026-09-03 (yêu
    cầu người dùng "qa bây giờ có nộp frame rồi")."""

    video_id: str
    frame_idx: int
    answer: str = ""


class SubmitTrakeIn(BaseModel):
    """TRAKE: nộp thẳng một chuỗi (có thể chỉ 1 frame) lên DRES, KHÔNG đụng giỏ."""

    video_id: str
    frame_ids: List[int]


class StageIn(BaseModel):
    """TRAKE: frame cho đúng một giai đoạn."""

    video_id: str
    frame_idx: int


class AddChainIn(BaseModel):
    """TRAKE: thêm MỘT chuỗi mới vào danh sách — một `frame_ids[i]` mỗi giai
    đoạn. `None` cho phép ở BẤT KỲ vị trí nào (không chỉ đuôi) — UI dùng khi
    bắt đầu một chuỗi mới ngay ở giai đoạn giữa chừng (⚡ GĐ i khi chưa có
    chuỗi nào cùng video), các vị trí trước đó chưa biết nên để trống."""

    video_id: str
    frame_ids: List[Optional[int]]


class BasketDoc(BaseModel):
    query_id: str
    task_type: str
    # TRAKE: NHIỀU chuỗi song song (2026-09-15, đảo "giỏ chỉ giữ 1 chuỗi") —
    # mỗi phần tử `{video_id, frame_ids, submitted?}`, xem submission/basket.py.
    chains: List[dict] = []
    items: List[dict] = []


def _as_doc(raw: dict) -> BasketDoc:
    return BasketDoc(
        query_id=raw["_id"],
        task_type=raw.get("task_type", "kis"),
        chains=raw.get("chains") or [],
        items=raw.get("items") or [],
    )


def _basket(ctx: Context = Depends(get_context)) -> Basket:
    return Basket(ctx.mongo)


@router.get("/{query_id}", response_model=BasketDoc)
def get_basket(query_id: str, b: Basket = Depends(_basket)) -> BasketDoc:
    return _as_doc(b.get(query_id))


@router.put("/{query_id}/task_type", response_model=BasketDoc)
async def set_task_type(query_id: str, task_type: str, b: Basket = Depends(_basket)) -> BasketDoc:
    if task_type not in validate.TASK_TYPES:
        raise HTTPException(400, "task_type phai thuoc %s" % (validate.TASK_TYPES,))
    doc = _as_doc(b.set_task_type(query_id, task_type))
    await ws_hub.broadcast_basket_change()
    return doc


@router.delete("/{query_id}", response_model=BasketDoc)
async def clear_basket(query_id: str, b: Basket = Depends(_basket)) -> BasketDoc:
    """Xoá sạch đáp án hiện tại — `item` (trake) lẫn `items` (kis/qa)."""
    doc = _as_doc(b.clear(query_id))
    await ws_hub.broadcast_basket_change()
    return doc


@router.post("/{query_id}/items", response_model=BasketDoc)
async def add_item(query_id: str, item: AddItemIn, b: Basket = Depends(_basket)) -> BasketDoc:
    """KIS/Q&A: thêm một ứng viên vào giỏ (bỏ qua nếu đã có sẵn)."""
    doc = _as_doc(b.add_item(query_id, item.video_id, item.frame_idx))
    await ws_hub.broadcast_basket_change()
    return doc


@router.delete("/{query_id}/items", response_model=BasketDoc)
async def remove_item(
    query_id: str, video_id: str, frame_idx: int, b: Basket = Depends(_basket)
) -> BasketDoc:
    doc = _as_doc(b.remove_item(query_id, video_id, frame_idx))
    await ws_hub.broadcast_basket_change()
    return doc


@router.post("/{query_id}/chains", response_model=BasketDoc)
async def add_chain(query_id: str, item: AddChainIn, b: Basket = Depends(_basket)) -> BasketDoc:
    """TRAKE: thêm MỘT chuỗi mới vào danh sách (không thay hẳn đáp án cũ —
    đảo 2026-09-15, xem `Basket.add_chain`). UI dùng cho nút "⚡ Vào giỏ" trên
    kết quả chain-search — một request duy nhất thay vì N lần `POST
    .../stage/{i}` nối tiếp."""
    doc = _as_doc(b.add_chain(query_id, item.video_id, item.frame_ids))
    await ws_hub.broadcast_basket_change()
    return doc


@router.delete("/{query_id}/chains/{chain_idx}", response_model=BasketDoc)
async def remove_chain(query_id: str, chain_idx: int, b: Basket = Depends(_basket)) -> BasketDoc:
    """TRAKE: bỏ hẳn MỘT chuỗi khỏi danh sách, không đụng các chuỗi khác."""
    doc = _as_doc(b.remove_chain(query_id, chain_idx))
    await ws_hub.broadcast_basket_change()
    return doc


@router.post("/{query_id}/chains/{chain_idx}/stage/reveal", response_model=BasketDoc)
async def reveal_chain_stage(query_id: str, chain_idx: int, b: Basket = Depends(_basket)) -> BasketDoc:
    """TRAKE: mở thêm MỘT ô trống ở cuối chuỗi thứ `chain_idx` để chọn thêm
    giai đoạn — xem `Basket.reveal_chain_stage`. Ai cũng bấm được, nhất quán
    với các thao tác khác trên team-strip (nộp/xoá chuỗi của bất kỳ ai).

    ⚠️ PHẢI khai TRƯỚC `/chains/{chain_idx}/stage/{stage}` — FastAPI match
    route theo thứ tự đăng ký, path param `{stage}` (int) sẽ nuốt mất chuỗi
    "reveal" nếu route này đứng sau, ra lỗi 422 "unable to parse 'reveal' as
    int" (bug thật đã gặp, xác nhận bằng Playwright: request gửi đúng nhưng
    422 vì bị route kia bắt nhầm)."""
    doc = _as_doc(b.reveal_chain_stage(query_id, chain_idx))
    await ws_hub.broadcast_basket_change()
    return doc


@router.post("/{query_id}/chains/{chain_idx}/stage/{stage}", response_model=BasketDoc)
async def set_chain_stage(
    query_id: str, chain_idx: int, stage: int, item: StageIn, b: Basket = Depends(_basket)
) -> BasketDoc:
    """TRAKE: gán frame cho đúng một giai đoạn (0-based) của chuỗi thứ `chain_idx`."""
    if stage >= settings.TRAKE_SLOTS:
        raise HTTPException(400, "stage %d vuot tran TRAKE_SLOTS=%d" % (stage, settings.TRAKE_SLOTS))
    doc = _as_doc(b.set_chain_stage(query_id, chain_idx, stage, item.video_id, item.frame_idx))
    await ws_hub.broadcast_basket_change()
    return doc


@router.delete("/{query_id}/chains/{chain_idx}/stage/{stage}", response_model=BasketDoc)
async def remove_chain_stage(
    query_id: str, chain_idx: int, stage: int, b: Basket = Depends(_basket)
) -> BasketDoc:
    doc = _as_doc(b.remove_chain_stage(query_id, chain_idx, stage))
    await ws_hub.broadcast_basket_change()
    return doc


class ValidationReport(BaseModel):
    ok: bool
    errors: List[str]
    warnings: List[str]


def _validate_all(task_type: str, doc: dict, mongo, n_stages: Optional[int]):
    """TRAKE giờ CŨNG là danh sách (2026-09-15, nhiều chuỗi song song) — validate
    TỪNG chuỗi riêng, gắn `row` = chỉ số của nó trong `chains` để biết lỗi
    thuộc chuỗi nào, y hệt cách KIS/Q&A validate từng ứng viên trong `items`."""
    issues = []
    if task_type == "trake":
        for row, chain in enumerate(doc.get("chains") or []):
            for issue in validate.validate(task_type, chain, mongo, n_stages):
                issue.row = row
                issues.append(issue)
        return issues
    for row, it in enumerate(doc.get("items") or []):
        for issue in validate.validate(task_type, it, mongo):
            issue.row = row
            issues.append(issue)
    return issues


def _validate_chain(chain: Optional[dict], mongo, n_stages: Optional[int]):
    """Validate ĐÚNG MỘT chuỗi TRAKE (dùng khi nộp một chuỗi cụ thể qua
    `chain_idx`, khác `_validate_all` — hàm đó validate CẢ danh sách cho
    `GET /validate`/`GET /export`)."""
    return validate.validate("trake", chain, mongo, n_stages)


@router.get("/{query_id}/validate", response_model=ValidationReport)
def check(
    query_id: str,
    n_stages: Optional[int] = None,
    b: Basket = Depends(_basket),
    ctx: Context = Depends(get_context),
) -> ValidationReport:
    doc = b.get(query_id)
    issues = _validate_all(doc.get("task_type", "kis"), doc, ctx.mongo, n_stages)
    return ValidationReport(
        ok=not validate.blocking(issues),
        errors=[str(i) for i in issues if i.blocking],
        warnings=[str(i) for i in issues if not i.blocking],
    )


@router.get("/{query_id}/export", response_class=PlainTextResponse)
def export_csv(
    query_id: str,
    n_stages: Optional[int] = None,
    force: bool = Query(False, description="Xuat ke ca khi con loi chan"),
    b: Basket = Depends(_basket),
    ctx: Context = Depends(get_context),
) -> PlainTextResponse:
    doc = b.get(query_id)
    task_type = doc.get("task_type", "kis")
    if task_type == "trake":
        rows = [
            dict(c, frame_ids=validate.trim_tail(c.get("frame_ids") or []))
            for c in (doc.get("chains") or [])
        ]
    else:
        rows = doc.get("items") or []

    # Chặn xuất khi còn lỗi nghiêm trọng — file sai định dạng vẫn nộp được nhưng
    # bị chấm 0, và lúc đó không còn cơ hội sửa.
    issues = _validate_all(task_type, doc, ctx.mongo, n_stages)
    blockers = validate.blocking(issues)
    if blockers and not force:
        raise HTTPException(400, "Con %d loi chan: %s" % (len(blockers), [str(i) for i in blockers]))

    return PlainTextResponse(
        export.to_csv(task_type, [r for r in rows if r]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="%s.csv"' % query_id},
    )


class DresSubmitReport(BaseModel):
    ok: bool
    submitted: int
    errors: List[str]
    # Phán quyết DRES cho lần nộp này (CORRECT/WRONG/...), None nếu DRES
    # không trả về được (xem `_record_verdict`) — KHÔNG chặn `ok`, tính năng
    # phụ, nộp vẫn thành công dù thiếu nhãn này.
    verdict: Optional[str] = None
    description: Optional[str] = None


def _record_verdict(ctx: Context, query_id: str, res: dict, frames: List[Tuple[str, int]]) -> Optional[str]:
    """Ghi phán quyết DRES của một lần nộp thành công vào `dres_verdicts`.

    Tính năng PHỤ, không được phép làm hỏng đường nộp đã thành công — mọi lỗi
    (DRES không đọc được task hiện tại, Mongo lỗi) đều NUỐT, giống cách
    `GeminiClient`/`Translator` tự tắt khi dịch vụ ngoài trục trặc. `query_id`
    CHÍNH LÀ tên người dùng (khoá giỏ, xem §3.5) nên dùng thẳng làm `user`."""
    verdict = res.get("submission")
    if not verdict:
        return None
    try:
        task = ctx.dres.current_task()
        Verdicts(ctx.mongo).record(task, query_id, verdict, frames)
    except Exception:
        pass
    return verdict


@router.post("/{query_id}/chains/{chain_idx}/submit-dres", response_model=DresSubmitReport)
async def submit_dres(
    query_id: str,
    chain_idx: int,
    n_stages: Optional[int] = None,
    b: Basket = Depends(_basket),
    ctx: Context = Depends(get_context),
) -> DresSubmitReport:
    """TRAKE: nộp MỘT chuỗi (`chains[chain_idx]`) trong danh sách nhiều chuỗi
    (2026-09-15, đảo "giỏ chỉ giữ 1 chuỗi" — xem submission/basket.py). KIS/Q&A
    nộp từng ứng viên riêng qua `/submit-item`, không có "cả giỏ" để nộp gộp."""
    doc = b.get(query_id)
    task_type = doc.get("task_type", "kis")
    if task_type != "trake":
        raise HTTPException(400, "task_type phai la trake — kis/qa dung /submit-item")
    chains = doc.get("chains") or []
    if not (0 <= chain_idx < len(chains)):
        raise HTTPException(404, "chain_idx %d khong ton tai" % chain_idx)
    chain = dict(chains[chain_idx], frame_ids=validate.trim_tail(chains[chain_idx].get("frame_ids") or []))

    # Chốt chặn giống /export: không nộp lên server chấm điểm thật khi còn lỗi
    # (chuỗi còn giai đoạn trống ở giữa / thừa giai đoạn).
    blockers = validate.blocking(_validate_chain(chain, ctx.mongo, n_stages))
    if blockers:
        raise HTTPException(400, "Con %d loi chan: %s" % (len(blockers), [str(i) for i in blockers]))

    video_id = chain.get("video_id")
    try:
        res = ctx.dres.submit_trake(video_id, chain["frame_ids"])
    except DresError as e:
        return DresSubmitReport(ok=False, submitted=0, errors=[str(e)])

    # Nộp thành công thì CHỈ đánh dấu, không xoá khỏi danh sách (2026-09-03,
    # đảo quyết định cũ "giỏ là hàng chờ nộp, không phải nhật ký"): mất chuỗi
    # ngay sau khi nộp làm không còn gì để đối chiếu khi nộp lại hoặc khi
    # người khác hỏi "đã thử chuỗi nào rồi". Nộp lỗi thì không đánh dấu, chuỗi
    # vẫn sạch cờ để còn sửa rồi nộp lại. Các chuỗi KHÁC trong danh sách không
    # bị đụng tới.
    b.mark_chain_submitted(query_id, chain_idx)
    # Cả N giai đoạn cùng mang đúng MỘT phán quyết — DRES chấm cả chuỗi TRAKE
    # như một submission duy nhất, không chấm riêng từng frame.
    verdict = _record_verdict(ctx, query_id, res, [(video_id, f) for f in chain["frame_ids"]])
    await ws_hub.broadcast_basket_change()
    return DresSubmitReport(ok=True, submitted=1, errors=[], verdict=verdict, description=res.get("description"))


@router.post("/{query_id}/submit-trake", response_model=DresSubmitReport)
async def submit_trake(
    query_id: str,
    item: SubmitTrakeIn,
    n_stages: Optional[int] = None,
    ctx: Context = Depends(get_context),
) -> DresSubmitReport:
    """TRAKE nộp nhanh: `n_stages` là N người dùng chọn cho RIÊNG lần nộp này —
    không đọc/ghi giỏ, chuỗi TRAKE đang nằm trong giỏ giữ nguyên (yêu cầu người
    dùng 2026-09-15 "N chỉ cho đơn nộp đó, không tính cái cũ")."""
    frame_ids = validate.trim_tail(item.frame_ids)
    blockers = validate.blocking(
        validate.validate("trake", {"video_id": item.video_id, "frame_ids": frame_ids}, ctx.mongo, n_stages)
    )
    if blockers:
        raise HTTPException(400, "Con %d loi chan: %s" % (len(blockers), [str(i) for i in blockers]))
    try:
        res = ctx.dres.submit_trake(item.video_id, frame_ids)
    except DresError as e:
        return DresSubmitReport(ok=False, submitted=0, errors=[str(e)])
    verdict = _record_verdict(ctx, query_id, res, [(item.video_id, f) for f in frame_ids])
    await ws_hub.broadcast_basket_change()
    return DresSubmitReport(ok=True, submitted=1, errors=[], verdict=verdict, description=res.get("description"))


@router.post("/{query_id}/submit-item", response_model=DresSubmitReport)
async def submit_item(
    query_id: str,
    item: SubmitItemIn,
    b: Basket = Depends(_basket),
    ctx: Context = Depends(get_context),
) -> DresSubmitReport:
    """KIS/Q&A: nộp thẳng MỘT frame lên DRES ngay lập tức. Không cần frame đó
    đã ở trong giỏ — đây là đường "nộp nhanh" ở lưới kết quả, bỏ qua giỏ hoàn
    toàn. Nếu đúng (video_id, frame_idx) đó ĐANG nằm trong giỏ (nộp từ nút
    trong panel giỏ) thì được ĐÁNH DẤU `submitted` sau khi nộp thành công —
    không xoá."""
    doc = b.get(query_id)
    task_type = doc.get("task_type", "kis")
    if task_type == "trake":
        raise HTTPException(400, "task_type la trake — dung /submit-dres cho ca chuoi")

    blockers = validate.blocking(validate.validate(task_type, item.model_dump(), ctx.mongo))
    if blockers:
        raise HTTPException(400, "Con %d loi chan: %s" % (len(blockers), [str(i) for i in blockers]))

    try:
        ms = vfr_pts.pts_ms(item.video_id, item.frame_idx)
        if ms is None:
            fps = ctx.mongo.get_fps(item.video_id)
            ms = int(round(item.frame_idx / fps * 1000))
        if task_type == "qa":
            res = ctx.dres.submit_qa(item.answer or "", item.video_id, ms)
        else:
            res = ctx.dres.submit_kis(item.video_id, ms)
    except DresError as e:
        return DresSubmitReport(ok=False, submitted=0, errors=[str(e)])

    verdict = _record_verdict(ctx, query_id, res, [(item.video_id, item.frame_idx)])
    # Nộp nhanh 🚀 bỏ qua giỏ; mọi frame đã nộp (đúng lẫn sai) ghim vào giỏ người nộp để cả team thấy.
    b.add_item(query_id, item.video_id, item.frame_idx)
    b.mark_item_submitted(query_id, item.video_id, item.frame_idx)
    await ws_hub.broadcast_basket_change()
    return DresSubmitReport(ok=True, submitted=1, errors=[], verdict=verdict, description=res.get("description"))


# ── phán quyết DRES ─────────────────────────────────────────────────────
# Router RIÊNG, KHÔNG prefix "/basket": phán quyết khoá theo TASK đang active
# trên DRES (submission/verdicts.py), không theo query_id của một giỏ cụ thể
# — gộp vào router trên sẽ cần "/basket/verdicts" đứng TRƯỚC "/basket/{query_id}"
# để khỏi bị nuốt mất, dựng router riêng đỡ phải canh thứ tự đó.
verdicts_router = APIRouter(tags=["submission"])


@verdicts_router.get("/config")
def ui_config() -> dict:
    return {"trake_slots": settings.TRAKE_SLOTS}


class EvaluationIn(BaseModel):
    evaluation_id: str = ""


_note = {"text": ""}


class NoteIn(BaseModel):
    text: str = ""


@verdicts_router.get("/note")
def get_note() -> dict:
    return _note


@verdicts_router.put("/note")
def set_note(body: NoteIn) -> dict:
    _note["text"] = body.text[:2000]
    return _note


@verdicts_router.get("/dres/evaluation")
def get_dres_evaluation(ctx: Context = Depends(get_context)) -> dict:
    return {"evaluation_id": ctx.dres._evaluation_id or ""}


@verdicts_router.put("/dres/evaluation")
def set_dres_evaluation(body: EvaluationIn, ctx: Context = Depends(get_context)) -> dict:
    """Rỗng = quay về tự dò evaluation ACTIVE ở lần nộp kế tiếp."""
    ctx.dres._evaluation_id = body.evaluation_id.strip() or None
    return {"evaluation_id": ctx.dres._evaluation_id or ""}


@verdicts_router.websocket("/ws/baskets")
async def ws_baskets(ws: WebSocket) -> None:
    """Đẩy tin "changed" ngay khi bất kỳ ai sửa giỏ hàng (§ws_hub) — client
    chỉ cần biết CÓ thay đổi rồi tự `GET /basket/{user}` lại cho cả 5 người,
    không gửi kèm nội dung gì. Poll định kỳ ở UI vẫn giữ làm lưới dự phòng khi
    kết nối này rớt."""
    await ws_hub.register(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        ws_hub.unregister(ws)


class VerdictOut(BaseModel):
    video_id: str
    frame_idx: int
    verdict: str
    user: str


class VerdictsOut(BaseModel):
    task: Optional[str]
    # Định dạng nộp SUY RA từ taskGroup DRES ('kis'/'qa'/'trake'/None) — UI
    # dùng để GỢI Ý "Nộp theo" đúng khớp task đang chạy, không tự đổi (2026-09-03,
    # theo yêu cầu người dùng "hỗ trợ trong việc người dùng tự chỉnh", KHÔNG
    # tự động chuyển — xem infer_task_kind() trong submission/dres.py).
    task_kind: Optional[str]
    verdicts: List[VerdictOut]


@verdicts_router.get("/verdicts", response_model=VerdictsOut)
def list_verdicts(ctx: Context = Depends(get_context)) -> VerdictsOut:
    """Phán quyết DRES của TASK ĐANG ACTIVE + gợi ý định dạng nộp — UI poll
    route này để (a) tô đỏ/xanh frame đã nộp, (b) gợi ý "Nộp theo" đúng task
   . `task=None` (DRES không đọc được task hiện tại —
    chưa cấu hình, không evaluation nào ACTIVE, mạng lỗi) trả danh sách RỖNG
    thay vì 500: đây là tính năng phụ, không được chặn UI."""
    try:
        info = ctx.dres.current_task_info()
    except DresError:
        return VerdictsOut(task=None, task_kind=None, verdicts=[])
    task = info["name"]
    task_kind = infer_task_kind(info.get("taskGroup", ""))
    return VerdictsOut(task=task, task_kind=task_kind, verdicts=Verdicts(ctx.mongo).list(task))
