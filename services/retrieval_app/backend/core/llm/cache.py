"""Cache kết quả gọi LLM, lưu ở Mongo.

Rewrite nằm trên đường chạy của MỌI lần tìm kiếm, thêm 1–2s mỗi lượt. Người dùng
gõ lại cùng một truy vấn liên tục khi dò kết quả, nên cache theo nội dung là cách
rẻ nhất để lấy lại độ trễ đó.

Cache ở Mongo chứ không trong tiến trình: nó sống qua lần restart backend, và
free tier chỉ có ~1.500 request/ngày nên mỗi lần gọi lại đều là lãng phí thật.
"""
import hashlib
import json
from typing import Optional

from core.stores.mongo import MongoStore


class LLMCache:
    def __init__(self, mongo: MongoStore):
        self.col = mongo.client[mongo.baskets.database.name]["llm_cache"]

    @staticmethod
    def key(model: str, kind: str, payload: object) -> str:
        # Khoá gồm cả model và kind: đổi model hay đổi loại prompt phải cho ra
        # bản dịch khác, không được dùng lại kết quả của cấu hình cũ.
        blob = json.dumps({"m": model, "k": kind, "p": payload}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[object]:
        doc = self.col.find_one({"_id": key})
        return doc["value"] if doc else None

    def put(self, key: str, value: object) -> None:
        self.col.update_one({"_id": key}, {"$set": {"value": value}}, upsert=True)

    def clear(self) -> None:
        self.col.delete_many({})
