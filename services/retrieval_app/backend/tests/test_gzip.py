"""Khoá quy tắc: gzip cho JSON, KHÔNG cho ảnh/video.

Đây là nguyên nhân thật của "mở lưới keyframe bị delay" (đo 2026-08-10, 60 ảnh
/ 6 kết nối song song: 2,4–3,5s có gzip vs 0,64s không). Starlette nén ở mức 9
ngay trên event loop, nên mỗi tấm JPEG chặn luôn mọi request khác — mà JPEG đã
nén sẵn nên không tiết kiệm được byte nào. Bỏ lớp chặn này ra là độ trễ quay
lại y như cũ, nên nó phải có test riêng.
"""
import asyncio

from main import _GzipTextOnly

JPEG = b"\xff\xd8\xff" + b"x" * 4000


async def _run(path: str, content_type: bytes) -> dict:
    async def app(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", content_type)],
            }
        )
        await send({"type": "http.response.body", "body": JPEG, "more_body": False})

    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "path": path,
        "headers": [(b"accept-encoding", b"gzip, deflate")],
    }
    await _GzipTextOnly(app, minimum_size=1000)(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    return {k.decode(): v.decode() for k, v in start["headers"]}


def test_anh_khong_bi_gzip():
    for path in ("/frame/image", "/frame/video"):
        assert "content-encoding" not in _headers(path, b"image/jpeg"), path


def test_json_van_duoc_gzip():
    assert _headers("/search", b"application/json").get("content-encoding") == "gzip"


def _headers(path: str, content_type: bytes) -> dict:
    return asyncio.get_event_loop_policy().new_event_loop().run_until_complete(_run(path, content_type))
