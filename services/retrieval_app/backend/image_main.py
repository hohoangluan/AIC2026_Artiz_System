"""Process RIÊNG chỉ phục vụ /frame/* (ảnh keyframe + video gốc).

Tách khỏi main.py (2026-08-21, xem AGENTS.md §3.4/§4) để đọc đĩa/decode mp4
không còn tranh GIL với /search CPU-bound — hai process, hai GIL độc lập.
Chỉ include `inspect.router`, KHÔNG import routers/tasks.py hay core/models
nào nạp GPU: `Context()` ở process này chỉ mở kết nối Mongo (đường dẫn ảnh +
fps), không ai gọi `ctx.encoder()`. Chỉ nghe `127.0.0.1` — main.py proxy
/frame/* sang đây, UI vẫn thấy đúng MỘT cổng 8445 ra ngoài.
"""
from fastapi import FastAPI

from routers import inspect

app = FastAPI(title="AIC2026 Image Backend", version="0.1.0")
app.include_router(inspect.router)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("image_main:app", host="127.0.0.1", port=8447)
