"""Unit test Round1Store — không chạm DB thật, fake collection chỉ mô phỏng
đúng hai thao tác store dùng tới (find_one/update_one upsert)."""
import pytest

from round1.store import MAX_ROWS, Round1Store

USER = "alice"


class FakeCollection(object):
    def __init__(self):
        self.docs = {}

    def find_one(self, query):
        return self.docs.get(query["_id"])

    def update_one(self, query, update, upsert=False):
        doc_id = query["_id"]
        doc = self.docs.setdefault(doc_id, {"_id": doc_id})
        doc.update(update["$set"])


class FakeMongo(object):
    def __init__(self):
        self.round1 = FakeCollection()


@pytest.fixture
def store():
    return Round1Store(FakeMongo())


def test_danh_sach_moi_rong_va_mac_dinh_kis(store):
    assert store.get(USER) == {"name": "query-p1-1-kis", "task": "kis", "rows": []}


def test_ten_mac_dinh_bam_theo_task(store):
    """Hậu tố tên file là thứ BTC đọc để biết loại truy vấn (§1 FORMAT) — tên
    mặc định phải đổi theo task, không được kẹt ở `-kis`."""
    store.set_meta(USER, "", "qa")
    assert store.get(USER)["name"] == "query-p1-1-qa"


def test_set_meta_task_khong_hop_le_bao_loi(store):
    with pytest.raises(ValueError):
        store.set_meta(USER, "q", "xyz")


def test_doi_task_xoa_sach_dong_cu(store):
    store.add_row(USER, {"video_id": "V1", "frame_idx": 10})
    doc = store.set_meta(USER, "query-2-trake", "trake")
    assert doc["rows"] == []


def test_doi_ten_giu_nguyen_dong(store):
    store.add_row(USER, {"video_id": "V1", "frame_idx": 10})
    doc = store.set_meta(USER, "query-9-kis", "kis")
    assert len(doc["rows"]) == 1


def test_add_row_tu_tang_rank(store):
    store.add_row(USER, {"video_id": "V1", "frame_idx": 10})
    doc, dup = store.add_row(USER, {"video_id": "V1", "frame_idx": 20})
    assert not dup
    assert doc["rows"] == [
        {"video_id": "V1", "frame_idx": 10, "rank": 1},
        {"video_id": "V1", "frame_idx": 20, "rank": 2},
    ]


def test_add_row_trung_khong_them_dong_moi(store):
    store.add_row(USER, {"video_id": "V1", "frame_idx": 10})
    doc, dup = store.add_row(USER, {"video_id": "V1", "frame_idx": 10})
    assert dup
    assert len(doc["rows"]) == 1


def test_add_row_trake_so_ca_chuoi_frame_ids(store):
    store.set_meta(USER, "q-trake", "trake")
    store.add_row(USER, {"video_id": "V1", "frame_ids": [1, 2, 3]})
    doc, dup = store.add_row(USER, {"video_id": "V1", "frame_ids": [1, 2, 4]})
    assert not dup
    assert len(doc["rows"]) == 2


def test_add_row_vuot_100_bao_loi(store):
    for i in range(MAX_ROWS):
        store.add_row(USER, {"video_id": "V1", "frame_idx": i})
    with pytest.raises(ValueError):
        store.add_row(USER, {"video_id": "V1", "frame_idx": 9999})


def test_delete_row_don_rank_lien_tuc(store):
    for i in range(3):
        store.add_row(USER, {"video_id": "V1", "frame_idx": i})
    rows = store.delete_row(USER, 2)["rows"]
    assert [r["rank"] for r in rows] == [1, 2]
    assert [r["frame_idx"] for r in rows] == [0, 2]


def test_reorder_dua_dong_cuoi_len_dau(store):
    for i in range(3):
        store.add_row(USER, {"video_id": "V1", "frame_idx": i})
    rows = store.reorder(USER, 3, 1)["rows"]
    assert [r["frame_idx"] for r in rows] == [2, 0, 1]
    assert [r["rank"] for r in rows] == [1, 2, 3]


def test_update_answer_sua_dung_dong(store):
    store.set_meta(USER, "q-qa", "qa")
    store.add_row(USER, {"video_id": "V1", "frame_idx": 1, "answer": ""})
    assert store.update_answer(USER, 1, "5")["rows"][0]["answer"] == "5"


def test_clear_xoa_dong_giu_ten_va_task(store):
    store.set_meta(USER, "query-3-qa", "qa")
    store.add_row(USER, {"video_id": "V1", "frame_idx": 1, "answer": "x"})
    doc = store.clear(USER)
    assert doc["rows"] == []
    assert doc["name"] == "query-3-qa" and doc["task"] == "qa"


def test_add_rows_fill_bo_qua_trung_va_giu_thu_tu(store):
    store.add_row(USER, {"video_id": "V1", "frame_idx": 5})
    doc, added = store.add_rows(
        USER,
        [
            {"video_id": "V1", "frame_idx": 5},  # trùng dòng đã chọn tay
            {"video_id": "V1", "frame_idx": 7},
            {"video_id": "V1", "frame_idx": 9},
        ],
    )
    assert added == 2
    assert [r["frame_idx"] for r in doc["rows"]] == [5, 7, 9]
    assert [r["rank"] for r in doc["rows"]] == [1, 2, 3]


def test_add_rows_dung_o_100_khong_bao_loi(store):
    doc, added = store.add_rows(USER, [{"video_id": "V1", "frame_idx": i} for i in range(150)])
    assert added == MAX_ROWS
    assert len(doc["rows"]) == MAX_ROWS
    assert doc["rows"][-1]["rank"] == MAX_ROWS


def test_add_rows_trong_khong_ghi_gi(store):
    store.add_row(USER, {"video_id": "V1", "frame_idx": 5})
    doc, added = store.add_rows(USER, [{"video_id": "V1", "frame_idx": 5}])
    assert added == 0 and len(doc["rows"]) == 1


def _qa_rows(store, pairs):
    store.set_meta(USER, "q-qa", "qa")
    for video_id, frame_idx in pairs:
        store.add_row(USER, {"video_id": video_id, "frame_idx": frame_idx, "answer": ""})


def test_spread_answer_chi_cham_dong_cung_video(store):
    _qa_rows(store, [("V1", 10), ("V1", 20), ("V2", 30)])
    store.update_answer(USER, 1, "màu xanh")
    doc, touched = store.spread_answer_to_video(USER, 1)
    assert touched == 1
    assert [r["answer"] for r in doc["rows"]] == ["màu xanh", "màu xanh", ""]


def test_spread_answer_ghi_de_dong_cung_video(store):
    """Bấm ⤵ là ý định "đáp án của cả video này là đây" — ghi đè, không chỉ
    điền chỗ trống, nếu không thì sửa lại một video đã lan là bất khả."""
    _qa_rows(store, [("V1", 10), ("V1", 20)])
    store.update_answer(USER, 2, "cũ")
    store.update_answer(USER, 1, "mới")
    doc, _ = store.spread_answer_to_video(USER, 1)
    assert [r["answer"] for r in doc["rows"]] == ["mới", "mới"]


def test_spread_answer_rank_khong_ton_tai(store):
    _qa_rows(store, [("V1", 10)])
    with pytest.raises(ValueError):
        store.spread_answer_to_video(USER, 99)


def test_fill_empty_from_top_chi_dien_cho_trong(store):
    _qa_rows(store, [("V1", 10), ("V2", 20), ("V3", 30)])
    store.update_answer(USER, 1, "màu xanh")
    store.update_answer(USER, 2, "màu đỏ")
    doc, filled = store.fill_empty_from_top(USER)
    assert filled == 1
    assert [r["answer"] for r in doc["rows"]] == ["màu xanh", "màu đỏ", "màu xanh"]


def test_fill_empty_from_top_can_dong_1_co_answer(store):
    """Answer rỗng bị chấm 0 kể cả khi đúng video+frame, nhưng lấy chuỗi rỗng
    làm mẫu thì điền cũng vô nghĩa — chặn sớm thay vì im lặng không làm gì."""
    _qa_rows(store, [("V1", 10), ("V2", 20)])
    store.update_answer(USER, 1, "   ")
    with pytest.raises(ValueError):
        store.fill_empty_from_top(USER)


def test_fill_empty_from_top_chay_lai_khong_doi_gi(store):
    _qa_rows(store, [("V1", 10), ("V2", 20)])
    store.update_answer(USER, 1, "màu xanh")
    store.fill_empty_from_top(USER)
    _, filled = store.fill_empty_from_top(USER)
    assert filled == 0


def test_fill_empty_giu_nguyen_khoang_trang_cua_dong_1(store):
    """Đề: khoảng trắng đầu/cuối GIỮ NGUYÊN. Nếu chép bản đã `.strip()` thì
    dòng 1 và dòng được điền mang hai chuỗi khác nhau — cùng một câu trả lời
    mà nộp ra hai giá trị."""
    _qa_rows(store, [("V1", 10), ("V2", 20)])
    store.update_answer(USER, 1, "  5  ")
    doc, filled = store.fill_empty_from_top(USER)
    assert filled == 1
    assert doc["rows"][0]["answer"] == doc["rows"][1]["answer"] == "  5  "


def test_update_answer_khong_trim(store):
    _qa_rows(store, [("V1", 10)])
    assert store.update_answer(USER, 1, "  5  ")["rows"][0]["answer"] == "  5  "
