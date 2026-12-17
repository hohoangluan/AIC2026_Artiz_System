"""Điểm vào FastAPI cho backend retrieval AIC 2026."""
import gc
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from config import settings
from core.context import get_context
from core.errors import FilterUnavailable, RetrievalUnavailable
from core.models.registry import get_encoder
from routers import submission, tasks

app = FastAPI(title="AIC2026 Retrieval Backend", version="0.1.0")

# UI chạy ở cổng khác nên trình duyệt coi là cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class _GzipTextOnly(GZipMiddleware):
    """Gzip cho JSON, KHÔNG cho ảnh/video.

    JPEG và mp4 đã nén sẵn: nén lại không giảm được byte nào, mà `compresslevel`
    mặc định của Starlette là 9 và việc nén chạy ngay trên event loop — nên mỗi
    ảnh keyframe chặn luôn mọi request khác. Đo 2026-08-10, 60 ảnh keyframe /
    6 kết nối song song: **2,4–3,5s có gzip vs 0,64s không gzip**. Đó chính là
    độ trễ khi mở lưới keyframe.

    Với `/frame/video` còn tệ hơn: mỗi lần tua sinh một `206 Partial Content`
    kèm `content-range`, gzip lại toàn bộ khúc đó ở mức 9 mỗi lần seek.
    """

    _RAW = ("/frame/image", "/frame/video")

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] == "http" and path in self._RAW:
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


# Kết quả tìm kiếm là JSON danh sách dài và lặp nhiều — nén lại rẻ hơn nhiều so
# với chi phí truyền.
app.add_middleware(_GzipTextOnly, minimum_size=1000)

app.include_router(tasks.router)
app.include_router(submission.router)
app.include_router(submission.verdicts_router)


# ── Proxy /frame/* sang process ảnh riêng (image_main.py) ────────────────
# /frame/* (đọc đĩa, decode mp4) tách process để không
# tranh GIL với /search CPU-bound. Proxy async (httpx) nên process NÀY không
# bị chặn chờ — GIL của process search rảnh ngay khi await; việc đọc/decode
# thật sự chạy trên GIL riêng của process ảnh.
_image_client = httpx.AsyncClient(base_url=settings.IMAGE_BACKEND_URL, timeout=30.0)
_FORWARD_REQ_HEADERS = ("range", "if-none-match", "if-modified-since")
_FORWARD_RESP_HEADERS = (
    "content-type", "content-length", "content-range", "accept-ranges",
    "cache-control", "etag", "last-modified",
)


@app.api_route("/frame/{path:path}", methods=["GET"])
async def proxy_frame(path: str, request: Request):
    req = _image_client.build_request(
        "GET",
        "/frame/%s" % path,
        params=request.query_params,
        headers={k: v for k, v in request.headers.items() if k.lower() in _FORWARD_REQ_HEADERS},
    )
    try:
        upstream = await _image_client.send(req, stream=True)
    except httpx.ConnectError:
        return JSONResponse(status_code=503, content={"detail": "Process anh (image_main.py) chua chay"})
    return StreamingResponse(
        upstream.aiter_raw(),
        status_code=upstream.status_code,
        headers={k: v for k, v in upstream.headers.items() if k.lower() in _FORWARD_RESP_HEADERS},
        background=BackgroundTask(upstream.aclose),
    )


@app.exception_handler(ValueError)
def bad_request(request: Request, exc: ValueError) -> JSONResponse:
    """Solver dùng ValueError cho payload không xử lý được (thiếu stages, Gemini
    tách hỏng). Không bắt thì FastAPI trả 500 trắng và UI không nói được gì."""
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(RetrievalUnavailable)
@app.exception_handler(FilterUnavailable)
def retrieval_unavailable(request: Request, exc: Exception) -> JSONResponse:
    """Một nhánh retrieval hoặc bước lọc object không chạy được.

    Không phục vụ kết quả bán phần: nơi gọi sẽ không phân biệt được "nhánh này
    không khớp gì" với "nhánh này đang chết" — xem core/fusion.py.
    """
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(settings.GpuUnavailableError)
def gpu_unavailable(request: Request, exc: settings.GpuUnavailableError) -> JSONResponse:
    """Không GPU nào rảnh — cố tình không lùi về CPU (xem GpuUnavailableError).
    503 để UI/gpu_watch.sh biết đây là "thử lại sau", không phải lỗi payload."""
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def _load_resident_models() -> dict:
    """Nạp encoder lên GPU; nó ở lại tới lúc tắt backend.

    `gpu_watch.sh` grep cờ `ready` và tiếp tục poll mỗi 20s khi còn false, nên
    máy dùng chung đang hết VRAM thì nó tự thử lại cho tới khi có chỗ.
    """
    ctx = get_context()
    detail = []
    try:
        ctx.encoder()
    except settings.GpuUnavailableError as e:
        detail.append(str(e))
    except Exception as e:
        detail.append("%s: %s" % (type(e).__name__, e))

    # Model dịch là ĐƯỜNG CHÍNH cho /rewrite (trước đây là dự phòng Gemini, giờ
    # dùng luôn). Hết VRAM cho nó thì bỏ qua chứ không kéo `ready` xuống false
    # — rewrite không nằm trong đường tìm kiếm nên hệ thống vẫn chạy.
    try:
        from core.models.translate import get_translator

        get_translator()
    except Exception as e:
        print("[startup] chua nap duoc model dich (/rewrite se khong hoat dong): %s" % e)

    if settings.RRF_W_CAPTION:
        for name in ("bge", "viemb"):
            try:
                get_encoder(name)
            except Exception as e:
                detail.append("%s: %s: %s" % (name, type(e).__name__, e))

    out ={"ready": not detail, "models": ctx.gpu_status()}
    if detail:
        out["detail"] = " | ".join(detail)
    return out


@app.on_event("startup")
def preload_models():
    print("[startup] nap model thuong tru:", _load_resident_models())
    # Hàng triệu object của torch/transformers/model sống suốt đời process; mỗi /search
    # tạo ~15k object pydantic làm GC chạy liên tục và lần nào cũng quét lại đống đó.
    # Freeze MỘT lần ở đây (không ở /warmup — gpu_watch gọi 20s/lần, sẽ đóng băng
    # luôn rác của request). Object bị freeze không bao giờ được GC vòng thu hồi, nên
    # chỉ hợp vì model không bao giờ bị gỡ ra nạp lại.
    gc.freeze()


@app.get("/warmup")
def warmup() -> dict:
    """Nạp model lên GPU nếu chưa có. `gpu_watch.sh` poll endpoint này để model
    tự lên GPU ngay khi máy dùng chung rảnh VRAM, thay vì để lần dùng đầu tiên
    phải chịu độ trễ nạp."""
    return _load_resident_models()


@app.get("/health")
def health() -> dict:
    """Kiểm tra cả ba store kèm số bản ghi, và khai báo phần GPU đang chiếm.

    Trỏ nhầm sang một Milvus rỗng vẫn trả 200 ở mọi endpoint, chỉ là không ra kết
    quả nào — nên health phải soi số bản ghi chứ không chỉ soi kết nối.

    Phần `gpu` có ở đây vì máy 8 card này dùng chung: backend giữ hai model
    thường trú, và người bên cạnh phải tra được card nào đang bị giữ, giữ bao
    nhiêu MB, phục vụ việc gì và dùng lần cuối lúc nào — bằng một lời gọi, không
    phải đi hỏi.
    """
    ctx = get_context()
    out = {"status": "ok", "stores": {}}

    for name, probe in (
        ("mongo", lambda: ctx.mongo.frames.estimated_document_count()),
        ("elastic", ctx.elastic.count),
        ("milvus", lambda: ctx.milvus.row_count(settings.RETRIEVER + "_frames")),
    ):
        try:
            count = probe()
            out["stores"][name] = {"ok": count > 0, "count": count}
            if count == 0:
                out["status"] = "degraded"
        except Exception as e:
            out["stores"][name] = {"ok": False, "error": str(e)}
            out["status"] = "degraded"

    out["gpu"] = {"resident_models": ctx.gpu_status(), "free_mb": settings.gpu_free_mb()}
    return out


# ── Phục vụ UI đã build ──────────────────────────────────────────────────
# Gắn SAU mọi router API, nếu không mount "/" sẽ nuốt hết các route phía trên.
#
# Vì sao cho backend phục vụ luôn UI: chạy hai cổng (UI + API) buộc phải forward
# hai cổng qua SSH/VPN, quên một cái là trang mở được nhưng trắng trơn. Một cổng
# thì cùng origin, không CORS, và chỉ phải mở một chỗ.
_UI_DIST = Path(__file__).resolve().parents[1] / "ui" / "dist"
if _UI_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_UI_DIST), html=True), name="ui")
else:
    print("[ui] Chua co %s — chay 'pnpm build' trong ui/ de backend phuc vu UI" % _UI_DIST)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8445, reload=True)
