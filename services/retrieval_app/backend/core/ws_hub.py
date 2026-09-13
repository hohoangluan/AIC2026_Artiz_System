"""Broadcast tối giản cho "ai đó vừa sửa giỏ hàng" — chỉ MỘT process uvicorn
(main.py, xem AGENTS.md §3.4), nên một set kết nối trong bộ nhớ tiến trình là
đủ, không cần Redis/pub-sub ngoài. Không phân biệt basket nào đổi — client
nhận tin là tự `reloadAllBaskets()` lại toàn bộ, y hệt một lượt poll."""
from typing import Set

from fastapi import WebSocket

_clients: Set[WebSocket] = set()


async def register(ws: WebSocket) -> None:
    await ws.accept()
    _clients.add(ws)


def unregister(ws: WebSocket) -> None:
    _clients.discard(ws)


async def broadcast_basket_change() -> None:
    for ws in list(_clients):
        try:
            await ws.send_text("changed")
        except Exception:
            _clients.discard(ws)
