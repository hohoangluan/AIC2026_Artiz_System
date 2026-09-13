"""Test giỏ đáp án. Dùng Mongo thật nhưng ghi vào DB riêng nên không đụng dữ liệu ingest.

KIS/Q&A: `items` là danh sách nhiều ứng viên, thêm/xoá riêng từng cái
(`add_item`/`remove_item`). TRAKE (không đổi): mỗi giai đoạn là một vị trí
trong `item.frame_ids`, sửa/xoá riêng từng vị trí.
"""
import pytest

from submission.basket import Basket

pytestmark = pytest.mark.live

QID = "__test_basket__"


@pytest.fixture
def basket(live):
    b = Basket(live.mongo)
    b.col.delete_one({"_id": QID})
    yield b
    b.col.delete_one({"_id": QID})


def test_gio_moi_luon_du_khoa(basket):
    doc = basket.get(QID)
    assert doc["item"] is None and doc["items"] == [] and doc["task_type"] == "kis"


def test_set_task_type_truoc_khi_them_item_khong_lam_vo_gio(basket):
    """Hồi quy: set_task_type upsert doc thiếu khoá "item" khiến get() nổ KeyError."""
    basket.set_task_type(QID, "trake")
    doc = basket.get(QID)
    assert doc["task_type"] == "trake"
    assert doc["item"] is None


def test_add_item_them_ung_vien_moi(basket):
    basket.add_item(QID, "V1", 10)
    basket.add_item(QID, "V1", 20)
    items = basket.get(QID)["items"]
    assert items == [
        {"video_id": "V1", "frame_idx": 10},
        {"video_id": "V1", "frame_idx": 20},
    ]


def test_add_item_trung_khong_nhan_doi(basket):
    basket.add_item(QID, "V1", 10)
    basket.add_item(QID, "V1", 10)
    assert basket.get(QID)["items"] == [{"video_id": "V1", "frame_idx": 10}]


def test_remove_item_chi_xoa_dung_ung_vien(basket):
    basket.add_item(QID, "V1", 10)
    basket.add_item(QID, "V1", 20)
    basket.remove_item(QID, "V1", 10)
    assert basket.get(QID)["items"] == [{"video_id": "V1", "frame_idx": 20}]


def test_doi_task_type_giu_nguyen_item_lan_items_cu(basket):
    """Đảo 2026-08-21: `item` (trake) và `items` (kis/qa) là hai trường Mongo
    tách biệt, không đụng hình dạng lẫn nhau — đổi task_type chỉ đổi CỜ đang
    active, KHÔNG còn xoá dữ liệu đã chọn ở định dạng kia (team-strip đọc cả
    hai trường bất kể task_type hiện tại, xem submission/basket.py)."""
    basket.add_item(QID, "V1", 10)
    basket.set_task_type(QID, "trake")
    doc = basket.get(QID)
    assert doc["task_type"] == "trake"
    assert doc["items"] == [{"video_id": "V1", "frame_idx": 10}]


def test_set_stage_gan_dung_vi_tri(basket):
    basket.set_stage(QID, 0, "V1", 100)
    basket.set_stage(QID, 2, "V1", 300)
    item = basket.get(QID)["item"]
    assert item["video_id"] == "V1"
    assert item["frame_ids"] == [100, None, 300]


def test_set_stage_thay_frame_cu_cua_chinh_giai_doan_do(basket):
    basket.set_stage(QID, 0, "V1", 100)
    basket.set_stage(QID, 0, "V1", 150)
    assert basket.get(QID)["item"]["frame_ids"] == [150]


def test_set_stage_doi_video_thi_xoa_cac_giai_doan_cu(basket):
    """TRAKE chỉ tính điểm khi cả chuỗi cùng một video — đổi video phải xoá
    sạch các giai đoạn thuộc video cũ chứ không giữ lại một chuỗi chắc sai."""
    basket.set_stage(QID, 0, "V1", 100)
    basket.set_stage(QID, 1, "V1", 200)
    basket.set_stage(QID, 0, "V2", 50)
    item = basket.get(QID)["item"]
    assert item["video_id"] == "V2"
    assert item["frame_ids"] == [50]


def test_remove_stage_chi_xoa_dung_vi_tri(basket):
    basket.set_stage(QID, 0, "V1", 100)
    basket.set_stage(QID, 1, "V1", 200)
    basket.remove_stage(QID, 0)
    assert basket.get(QID)["item"]["frame_ids"] == [None, 200]


def test_clear_xoa_sach_item(basket):
    basket.set_stage(QID, 0, "V1", 10)
    basket.clear(QID)
    assert basket.get(QID)["item"] is None


def test_clear_xoa_sach_items_kis_qa(basket):
    basket.add_item(QID, "V1", 10)
    basket.add_item(QID, "V1", 20)
    basket.clear(QID)
    assert basket.get(QID)["items"] == []


def test_set_stage_ep_task_type_ve_trake(basket):
    """Hồi quy: set_stage ghi item hình dạng TRAKE (frame_ids) nhưng không đổi
    task_type. Nếu task_type đang là kis/qa thì validate() đọc item bằng
    nhánh kis/qa (tìm frame_idx, không có) và luôn chặn — submit-dres/export
    lỗi 400 dù item vừa chọn hợp lệ. UI "⚡ Vào giỏ"/"GĐ i" ở kết quả chain
    không ép task='trake' trước khi gọi, nên lỗi này xảy ra thật."""
    basket.set_stage(QID, 0, "V1", 100)
    assert basket.get(QID)["task_type"] == "trake"


def test_set_stages_ep_task_type_ve_trake(basket):
    basket.set_stages(QID, "V1", [100, 200])
    assert basket.get(QID)["task_type"] == "trake"


def test_mark_item_submitted_giu_item_va_dat_co(basket):
    """Nộp xong KHÔNG xoá khỏi giỏ (2026-09-03) — chỉ ứng viên được nộp mang cờ."""
    basket.add_item(QID, "V1", 10)
    basket.add_item(QID, "V1", 20)
    basket.mark_item_submitted(QID, "V1", 10)
    assert basket.get(QID)["items"] == [
        {"video_id": "V1", "frame_idx": 10, "submitted": True},
        {"video_id": "V1", "frame_idx": 20},
    ]


def test_mark_item_submitted_frame_ngoai_gio_khong_them_moi(basket):
    """Đường 🚀 nộp nhanh ở lưới kết quả bỏ qua giỏ — không biến giỏ thành nhật ký."""
    basket.add_item(QID, "V1", 10)
    basket.mark_item_submitted(QID, "V9", 99)
    assert basket.get(QID)["items"] == [{"video_id": "V1", "frame_idx": 10}]


def test_sua_chuoi_trake_lam_rung_co_submitted(basket):
    """Chuỗi đã khác thì không còn là chuỗi đã nộp."""
    basket.set_stages(QID, "V1", [10, 20])
    basket.mark_chain_submitted(QID)
    assert basket.get(QID)["item"]["submitted"] is True

    basket.set_stage(QID, 1, "V1", 30)
    assert "submitted" not in basket.get(QID)["item"]

    basket.mark_chain_submitted(QID)
    basket.remove_stage(QID, 1)
    assert "submitted" not in basket.get(QID)["item"]

    basket.mark_chain_submitted(QID)
    basket.set_stages(QID, "V1", [10, 20])
    assert "submitted" not in basket.get(QID)["item"]
