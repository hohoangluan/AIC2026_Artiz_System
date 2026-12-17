"""Test giỏ đáp án. Dùng Mongo thật nhưng ghi vào DB riêng nên không đụng dữ liệu ingest.

KIS/Q&A: `items` là danh sách nhiều ứng viên, thêm/xoá riêng từng cái
(`add_item`/`remove_item`). TRAKE (2026-09-15, đảo "giỏ chỉ giữ 1 chuỗi"):
`chains` CŨNG là danh sách nhiều chuỗi song song — mỗi chuỗi thêm bằng
`add_chain`, sửa/xoá từng giai đoạn bằng `set_chain_stage`/`remove_chain_stage`
theo đúng `chain_idx` của nó trong danh sách.
"""
import pytest

from config import settings
from submission.basket import Basket

pytestmark = pytest.mark.live

QID = "__test_basket__"


@pytest.fixture
def basket(live):
    b = Basket(live.mongo)
    b.col.delete_one({"_id": QID})
    yield b
    b.col.delete_one({"_id": QID})


def _no_ts(items):
    """Bỏ `added_at` (epoch giây, khác nhau mỗi lần chạy) trước khi so sánh
    bằng `==` — test chỉ quan tâm hình dạng dữ liệu, không quan tâm mốc giờ
    thật."""
    return [{k: v for k, v in it.items() if k != "added_at"} for it in items]


def test_gio_moi_luon_du_khoa(basket):
    doc = basket.get(QID)
    assert doc["chains"] == [] and doc["items"] == [] and doc["task_type"] == "kis"


def test_set_task_type_truoc_khi_them_chain_khong_lam_vo_gio(basket):
    """Hồi quy: set_task_type upsert doc thiếu khoá "chains" khiến get() nổ KeyError."""
    basket.set_task_type(QID, "trake")
    doc = basket.get(QID)
    assert doc["task_type"] == "trake"
    assert doc["chains"] == []


def test_add_item_them_ung_vien_moi(basket):
    basket.add_item(QID, "V1", 10)
    basket.add_item(QID, "V1", 20)
    items = basket.get(QID)["items"]
    assert _no_ts(items) == [
        {"video_id": "V1", "frame_idx": 10},
        {"video_id": "V1", "frame_idx": 20},
    ]


def test_add_item_trung_khong_nhan_doi(basket):
    basket.add_item(QID, "V1", 10)
    basket.add_item(QID, "V1", 10)
    assert _no_ts(basket.get(QID)["items"]) == [{"video_id": "V1", "frame_idx": 10}]


def test_remove_item_chi_xoa_dung_ung_vien(basket):
    basket.add_item(QID, "V1", 10)
    basket.add_item(QID, "V1", 20)
    basket.remove_item(QID, "V1", 10)
    assert _no_ts(basket.get(QID)["items"]) == [{"video_id": "V1", "frame_idx": 20}]


def test_doi_task_type_giu_nguyen_chains_lan_items_cu(basket):
    """Đảo 2026-08-21: `chains` (trake) và `items` (kis/qa) là hai trường Mongo
    tách biệt, không đụng hình dạng lẫn nhau — đổi task_type chỉ đổi CỜ đang
    active, KHÔNG còn xoá dữ liệu đã chọn ở định dạng kia (team-strip đọc cả
    hai trường bất kể task_type hiện tại, xem submission/basket.py)."""
    basket.add_item(QID, "V1", 10)
    basket.set_task_type(QID, "trake")
    doc = basket.get(QID)
    assert doc["task_type"] == "trake"
    assert _no_ts(doc["items"]) == [{"video_id": "V1", "frame_idx": 10}]


def test_add_chain_them_chuoi_moi(basket):
    basket.add_chain(QID, "V1", [100, 200])
    chains = basket.get(QID)["chains"]
    assert _no_ts(chains) == [{"video_id": "V1", "frame_ids": [100, 200]}]


def test_add_chain_giu_song_song_nhieu_chuoi(basket):
    """Người dùng chỉ ra: giỏ tách theo user thì nhiều người giữ được nhiều
    chuỗi khác video song song — một người cũng nên giữ được nhiều chuỗi
    "đang nghi ngờ" cùng lúc để so sánh trước khi nộp (2026-09-15)."""
    basket.add_chain(QID, "V1", [100])
    basket.add_chain(QID, "V2", [50, 60])
    chains = basket.get(QID)["chains"]
    assert _no_ts(chains) == [
        {"video_id": "V1", "frame_ids": [100]},
        {"video_id": "V2", "frame_ids": [50, 60]},
    ]


def test_add_chain_trung_khong_nhan_doi(basket):
    basket.add_chain(QID, "V1", [100, 200])
    basket.add_chain(QID, "V1", [100, 200])
    assert _no_ts(basket.get(QID)["chains"]) == [{"video_id": "V1", "frame_ids": [100, 200]}]


def test_remove_chain_chi_xoa_dung_chuoi(basket):
    basket.add_chain(QID, "V1", [100])
    basket.add_chain(QID, "V2", [200])
    basket.remove_chain(QID, 0)
    assert _no_ts(basket.get(QID)["chains"]) == [{"video_id": "V2", "frame_ids": [200]}]


def test_set_chain_stage_gan_dung_vi_tri(basket):
    basket.add_chain(QID, "V1", [])
    basket.set_chain_stage(QID, 0, 0, "V1", 100)
    basket.set_chain_stage(QID, 0, 2, "V1", 300)
    chain = basket.get(QID)["chains"][0]
    assert chain["video_id"] == "V1"
    assert chain["frame_ids"] == [100, None, 300]


def test_set_chain_stage_khong_dung_chain_khac(basket):
    """Sửa giai đoạn của chuỗi 0 không được đụng chuỗi 1."""
    basket.add_chain(QID, "V1", [100])
    basket.add_chain(QID, "V2", [200])
    basket.set_chain_stage(QID, 0, 1, "V1", 150)
    chains = basket.get(QID)["chains"]
    assert chains[0]["frame_ids"] == [100, 150]
    assert chains[1]["frame_ids"] == [200]


def test_set_chain_stage_thay_frame_cu_cua_chinh_giai_doan_do(basket):
    basket.add_chain(QID, "V1", [100])
    basket.set_chain_stage(QID, 0, 0, "V1", 150)
    assert basket.get(QID)["chains"][0]["frame_ids"] == [150]


def test_set_chain_stage_doi_video_thi_xoa_cac_giai_doan_cu(basket):
    """TRAKE chỉ tính điểm khi cả chuỗi cùng một video — đổi video phải xoá
    sạch các giai đoạn thuộc video cũ chứ không giữ lại một chuỗi chắc sai."""
    basket.add_chain(QID, "V1", [100, 200])
    basket.set_chain_stage(QID, 0, 0, "V2", 50)
    chain = basket.get(QID)["chains"][0]
    assert chain["video_id"] == "V2"
    assert chain["frame_ids"] == [50]


def test_set_chain_stage_chain_idx_khong_ton_tai_thi_no_op(basket):
    doc = basket.set_chain_stage(QID, 0, 0, "V1", 100)
    assert doc["chains"] == []


def test_remove_chain_stage_chi_xoa_dung_vi_tri(basket):
    basket.add_chain(QID, "V1", [100, 200])
    basket.remove_chain_stage(QID, 0, 0)
    assert basket.get(QID)["chains"][0]["frame_ids"] == [None, 200]


def test_reveal_chain_stage_chi_mo_them_mot_o_cuoi(basket):
    basket.add_chain(QID, "V1", [100])
    basket.reveal_chain_stage(QID, 0)
    assert basket.get(QID)["chains"][0]["frame_ids"] == [100, None]


def test_reveal_chain_stage_chain_idx_khong_ton_tai_thi_no_op(basket):
    doc = basket.reveal_chain_stage(QID, 0)
    assert doc["chains"] == []


def test_reveal_chain_stage_khong_vuot_tran_trake_slots(basket):
    basket.add_chain(QID, "V1", [100])
    for _ in range(settings.TRAKE_SLOTS):
        basket.reveal_chain_stage(QID, 0)
    assert len(basket.get(QID)["chains"][0]["frame_ids"]) == settings.TRAKE_SLOTS


def test_clear_xoa_sach_chains(basket):
    basket.add_chain(QID, "V1", [10])
    basket.clear(QID)
    assert basket.get(QID)["chains"] == []


def test_clear_xoa_sach_items_kis_qa(basket):
    basket.add_item(QID, "V1", 10)
    basket.add_item(QID, "V1", 20)
    basket.clear(QID)
    assert basket.get(QID)["items"] == []


def test_add_chain_ep_task_type_ve_trake(basket):
    """Hồi quy: add_chain ghi chain hình dạng TRAKE (frame_ids) nhưng không đổi
    task_type. Nếu task_type đang là kis/qa thì validate() đọc bằng nhánh
    kis/qa (tìm frame_idx, không có) và luôn chặn — submit-dres/export lỗi 400
    dù chuỗi vừa chọn hợp lệ. UI "⚡ Vào giỏ"/"GĐ i" ở kết quả chain không ép
    task='trake' trước khi gọi, nên lỗi này xảy ra thật."""
    basket.add_chain(QID, "V1", [100])
    assert basket.get(QID)["task_type"] == "trake"


def test_mark_item_submitted_giu_item_va_dat_co(basket):
    """Nộp xong KHÔNG xoá khỏi giỏ (2026-09-03) — chỉ ứng viên được nộp mang cờ."""
    basket.add_item(QID, "V1", 10)
    basket.add_item(QID, "V1", 20)
    basket.mark_item_submitted(QID, "V1", 10)
    assert _no_ts(basket.get(QID)["items"]) == [
        {"video_id": "V1", "frame_idx": 10, "submitted": True},
        {"video_id": "V1", "frame_idx": 20},
    ]


def test_mark_item_submitted_frame_ngoai_gio_khong_them_moi(basket):
    """Đường 🚀 nộp nhanh ở lưới kết quả bỏ qua giỏ — không biến giỏ thành nhật ký."""
    basket.add_item(QID, "V1", 10)
    basket.mark_item_submitted(QID, "V9", 99)
    assert _no_ts(basket.get(QID)["items"]) == [{"video_id": "V1", "frame_idx": 10}]


def test_mark_chain_submitted_chi_dat_co_dung_chuoi(basket):
    """Đánh dấu chuỗi 0 đã nộp không được đụng chuỗi 1."""
    basket.add_chain(QID, "V1", [10, 20])
    basket.add_chain(QID, "V2", [30])
    basket.mark_chain_submitted(QID, 0)
    chains = basket.get(QID)["chains"]
    assert chains[0]["submitted"] is True
    assert "submitted" not in chains[1]


def test_sua_chuoi_trake_lam_rung_co_submitted(basket):
    """Chuỗi đã khác thì không còn là chuỗi đã nộp."""
    basket.add_chain(QID, "V1", [10, 20])
    basket.mark_chain_submitted(QID, 0)
    assert basket.get(QID)["chains"][0]["submitted"] is True

    basket.set_chain_stage(QID, 0, 1, "V1", 30)
    assert "submitted" not in basket.get(QID)["chains"][0]

    basket.mark_chain_submitted(QID, 0)
    basket.remove_chain_stage(QID, 0, 1)
    assert "submitted" not in basket.get(QID)["chains"][0]


def test_doc_cu_con_field_item_don_duoc_nang_cap_thanh_chains(basket):
    """Migrate-on-read: doc CŨ (trước 2026-09-15) chỉ có `item` đơn, chưa có
    `chains` — get() phải tự bọc thành `chains=[item]`, không mất dữ liệu thật
    đang có của người dùng khác lúc đổi."""
    basket.col.update_one(
        {"_id": QID},
        {"$set": {"task_type": "trake", "item": {"video_id": "V1", "frame_ids": [10, 20]}}},
        upsert=True,
    )
    assert basket.get(QID)["chains"] == [{"video_id": "V1", "frame_ids": [10, 20]}]
