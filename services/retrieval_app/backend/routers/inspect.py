"""Route soi chi tiết một frame và vùng lân cận của nó.

Dùng chung cho cả ba bài toán: sau khi retrieval chỉ ra "khoảng này", người dùng
cần nhích tới đúng frame để nộp.
"""
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from config import settings
from core import vfr_pts
from core import video as video_util
from core.context import Context, get_context
from core.schemas import FrameInfo, FrameRef


def _time_s(video_id: str, frame_idx: int, fps: float) -> float:
    """N001–N100 là VFR: frame_idx/fps sai, dùng pts thật khi có (§vfr_pts)."""
    ms = vfr_pts.pts_ms(video_id, frame_idx)
    return round(ms / 1000, 3) if ms is not None else round(frame_idx / fps, 3)

router = APIRouter(prefix="/frame", tags=["inspect"])


class NeighborFrame(BaseModel):
    frame_idx: int
    time_s: float


class NeighborsResponse(BaseModel):
    video_id: str
    center: int
    total_frames: Optional[int]
    fps: float
    frames: List[NeighborFrame]


@router.get("/info", response_model=FrameInfo)
def frame_info(video_id: str, frame_idx: int, ctx: Context = Depends(get_context)) -> FrameInfo:
    doc = ctx.mongo.get_frame(video_id, frame_idx) or {}
    es = ctx.elastic.get_frame(video_id, frame_idx) or {}
    if not doc and not es:
        raise HTTPException(404, "Khong tim thay frame %s:%d" % (video_id, frame_idx))

    return FrameInfo(
        frame=FrameRef(
            video_id=video_id,
            frame_idx=frame_idx,
            keyframe_id=str(doc.get("_id", "")),
            shot_id=doc.get("shot_id") or "",
            timestamp_ms=int(doc.get("timestamp_ms") or es.get("timestamp_ms") or 0),
        ),
        image_url=video_util.image_url(video_id, frame_idx),
        ocr_text=doc.get("ocr_text") or es.get("ocr_text") or "",
        ocr_api=doc.get("ocr_api") or es.get("ocr_api") or "",
        caption=doc.get("caption") or es.get("caption") or "",
        transcript=es.get("transcript") or "",
        objects=doc.get("objects") or {},
    )


@router.get("/neighbors", response_model=NeighborsResponse)
def neighbors(
    video_id: str,
    frame_idx: int,
    before: int = Query(120, ge=0, le=50000, description="So frame_idx lui ve TRUOC center"),
    after: int = Query(1000, ge=0, le=50000, description="So frame_idx tien ve SAU center"),
    step: int = Query(10, ge=1, le=100),
    client: str = Query("", description="Ai dang hover — chi de huy job nap truoc cua chinh ho"),
    ctx: Context = Depends(get_context),
) -> NeighborsResponse:
    """Liệt kê các frame GỐC quanh một candidate.

    `before`/`after` bất đối xứng — UI tải chủ yếu về SAU center (nút
    "Tải thêm" chỉ nới `after`). Chỉ trả danh sách chỉ số, ảnh lấy riêng qua
    /frame/image — để UI tải lười, không phải chờ decode hàng trăm frame
    trong một request.
    """
    total = video_util.frame_count(video_id)
    fps = ctx.mongo.get_fps(video_id)
    idxs = video_util.neighbor_indices(frame_idx, before, after, step, total)
    # Bắt đầu nạp ảnh vào cache NGAY, chạy nền. Giao diện còn phải render xong
    # rồi mới xin ảnh, nên vài trăm ms đó là thời gian nạp miễn phí.
    video_util.warm_window(video_id, idxs, client)
    return NeighborsResponse(
        video_id=video_id,
        center=frame_idx,
        total_frames=total,
        fps=fps,
        frames=[NeighborFrame(frame_idx=i, time_s=_time_s(video_id, i, fps)) for i in idxs],
    )


@router.get("/keyframes", response_model=NeighborsResponse)
def keyframes(video_id: str, ctx: Context = Depends(get_context)) -> NeighborsResponse:
    """Toàn bộ keyframe đã index của một video — cái nhìn tổng quan cả video,
    dùng làm mức soi TRƯỚC khi nhích xuống mức frame gốc ở /frame/neighbors.

    Ảnh của các frame này đọc thẳng từ file .jpg trên đĩa (`resolve_image_path`),
    không phải decode mp4, nên không cần warm_window() như /frame/neighbors.
    """
    fps = ctx.mongo.get_fps(video_id)
    idxs = ctx.mongo.list_keyframes(video_id)
    return NeighborsResponse(
        video_id=video_id,
        center=idxs[0] if idxs else 0,
        total_frames=len(idxs),
        fps=fps,
        frames=[NeighborFrame(frame_idx=i, time_s=_time_s(video_id, i, fps)) for i in idxs],
    )


@router.get("/video")
def frame_video(video_id: str):
    """Phát thẳng file mp4 gốc để xem cả đoạn quanh khoảnh khắc.

    Trả nguyên file; Starlette tự xử lý header Range nên trình duyệt tua tới
    giây bất kỳ mà không phải tải hết (file trung vị 71 MB, lớn nhất 341 MB).
    Video là H.264/AAC nên phát được thẳng bằng thẻ <video>, không phải chuyển mã.
    """
    path = video_util.playback_path(video_id)
    if path is None:
        raise HTTPException(404, "Khong co file mp4 cua %s" % video_id)
    return FileResponse(
        str(path),
        # .mov của N* cũng là H.264 trong container ISO-BMFF: khai video/mp4 để Chrome
        # chịu phát (video/quicktime thì Chrome từ chối).
        media_type="video/mp4",
        headers={"Cache-Control": "public, max-age=2592000"},
    )


@router.get("/image")
def frame_image(
    video_id: str,
    frame_idx: int,
    w: Optional[int] = Query(
        None, ge=32, le=1280, description="Resize ve toi da w px (thumbnail luoi) — bo trong = anh goc"
    ),
    ctx: Context = Depends(get_context),
):
    """Ảnh của một frame.

    Ưu tiên file keyframe có sẵn (đọc đĩa, ~10ms); nếu frame_idx không phải
    keyframe thì decode từ mp4.

    Cache do /frame/neighbors nạp sẵn từ trước; ở đây chỉ tra cache, miss thì
    decode đúng một frame.

    `w` cho lưới ô nhỏ (kết quả tìm kiếm, ALL KEYFRAMES,...): ảnh gốc 1280x720
    nặng hơn nhiều so với ô hiển thị thực tế — xem `video_util.get_thumbnail`.
    `w == THUMB_WIDTH` mà keyframe đã có thumbnail tạo sẵn (make_thumbs.py) thì
    trả thẳng file, không đụng Mongo lẫn CPU.
    Không truyền `w` (ZoomView, xem video) thì trả nguyên ảnh gốc như cũ.
    """
    if w == settings.THUMB_WIDTH:
        thumb = video_util.read_thumb(video_id, frame_idx)
        if thumb is not None:
            return Response(
                content=thumb,
                media_type="image/jpeg",
                headers={"Cache-Control": "public, max-age=2592000, immutable"},
            )

    path = ctx.mongo.resolve_image_path(video_id, frame_idx)
    if path is not None:
        if w is None:
            return FileResponse(
                str(path),
                media_type="image/jpeg",
                headers={"Cache-Control": "public, max-age=2592000, immutable"},
            )
        data = video_util.get_thumbnail(video_id, frame_idx, w, path.read_bytes())
    elif w == settings.THUMB_WIDTH:
        data = video_util.get_grid_thumb(video_id, frame_idx)
    else:
        data = video_util.get_jpeg(video_id, frame_idx)
        if data is not None and w is not None:
            data = video_util.get_thumbnail(video_id, frame_idx, w, data)
    if data is None:
        raise HTTPException(404, "Khong doc duoc frame %s:%d" % (video_id, frame_idx))

    # Ảnh của một frame cố định không bao giờ đổi -> cho trình duyệt cache luôn.
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=2592000, immutable"},
    )
