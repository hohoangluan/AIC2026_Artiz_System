"""Client Gemini gọi thẳng REST API.

Không dùng SDK google-genai vì nó yêu cầu Python >= 3.9 còn host là 3.8.10.
REST chỉ là một POST JSON nên tự gọi bằng httpx vừa đủ, lại bớt một phụ thuộc.

Đây là dịch vụ NGOÀI duy nhất của backend. Mọi lỗi (mất mạng, hết quota, timeout)
đều phải nuốt và trả None để nơi gọi lùi về hành vi không-LLM — không bao giờ
được làm hỏng một lượt tìm kiếm.
"""
import base64
import json
import re
from typing import List, Optional

import httpx

from config import settings

_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent"


class GeminiError(Exception):
    pass


class GeminiClient:
    def __init__(self, api_key: Optional[str] = None, timeout: float = None):
        self.api_key = api_key if api_key is not None else settings.GEMINI_API_KEY
        self.timeout = timeout or settings.GEMINI_TIMEOUT

    def available(self) -> bool:
        return bool(self.api_key)

    def generate(
        self,
        model: str,
        prompt: str,
        images: Optional[List[bytes]] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        timeout: Optional[float] = None,
    ) -> Optional[str]:
        """Trả text sinh ra, hoặc None nếu gọi thất bại.

        temperature=0 mặc định: rewrite và VQA cần kết quả lặp lại được, nếu mỗi
        lần gọi ra một bản khác thì cache vô nghĩa và không debug được.
        """
        if not self.available():
            return None

        parts = [{"text": prompt}]
        for img in images or []:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(img).decode("ascii"),
                    }
                }
            )

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            },
        }

        try:
            resp = httpx.post(
                _ENDPOINT % model,
                params={"key": self.api_key},
                json=payload,
                timeout=timeout or self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print("[gemini] goi that bai (%s): %s" % (model, e))
            return None

        return _extract_text(data)


def _extract_text(data: dict) -> Optional[str]:
    """Bóc text ra khỏi response.

    Candidate có thể rỗng khi bị chặn bởi safety filter hoặc khi model tiêu hết
    token vào phần suy nghĩ — cả hai trường hợp đều phải trả None chứ không nổ.
    """
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        return None
    text = "".join(p.get("text", "") for p in parts).strip()
    return text or None


def parse_json_block(text: Optional[str]) -> Optional[object]:
    """Đọc JSON từ output của model.

    Model hay bọc JSON trong ```json ... ``` dù prompt đã dặn không. Gỡ rào trước
    khi parse thay vì siết prompt, vì siết prompt không bao giờ đảm bảo 100%.
    """
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if m:
        text = m.group(1)
    try:
        return json.loads(text.strip())
    except ValueError:
        return None
