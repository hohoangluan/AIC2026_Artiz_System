from round1.csv_export import list_csv


def test_kis_csv_dung_format():
    doc = {"task": "kis", "rows": [{"video_id": "L00_V000", "frame_idx": 1234, "rank": 1}]}
    assert list_csv(doc) == "L00_V000,1234\n"


def test_qa_csv_quote_answer_co_dau_phay():
    doc = {
        "task": "qa",
        "rows": [{"video_id": "L03_V005", "frame_idx": 2800, "answer": "Màu đỏ, rất đẹp", "rank": 1}],
    }
    assert list_csv(doc) == 'L03_V005,2800,"Màu đỏ, rất đẹp"\n'


def test_qa_csv_escape_dau_ngoac_kep():
    doc = {"task": "qa", "rows": [{"video_id": "V1", "frame_idx": 1, "answer": 'noi "xin chao"', "rank": 1}]}
    assert list_csv(doc) == 'V1,1,"noi ""xin chao"""\n'


def test_trake_csv_nhieu_cot_frame():
    doc = {"task": "trake", "rows": [{"video_id": "L10_V001", "frame_ids": [1200, 1850, 2100, 2450], "rank": 1}]}
    assert list_csv(doc) == "L10_V001,1200,1850,2100,2450\n"


def test_nhieu_dong_giu_dung_thu_tu_rank():
    doc = {
        "task": "kis",
        "rows": [
            {"video_id": "V1", "frame_idx": 1, "rank": 1},
            {"video_id": "V2", "frame_idx": 2, "rank": 2},
        ],
    }
    assert list_csv(doc) == "V1,1\nV2,2\n"


# ── Quy tắc ký tự đặc biệt của đề (§ "Xử lý ký tự đặc biệt") ────────────────
# Đề cho phép quote answer đơn giản hoặc không; ta chọn nhánh "an toàn nhất"
# BTC khuyến nghị: answer LUÔN quote, bất kể nội dung. video_id/frame_idx vẫn
# chỉ quote khi cần (luôn là chuỗi/số đơn giản trong thực tế).


def test_answer_don_gian_luon_quote():
    """`5`, `Năm người`, `Màu đỏ` — vẫn quote dù không có ký tự đặc biệt."""
    for ans in ("5", "Năm người", "Màu đỏ", "Ba"):
        doc = {"task": "qa", "rows": [{"video_id": "V1", "frame_idx": 1, "answer": ans}]}
        assert list_csv(doc) == 'V1,1,"%s"\n' % ans


def test_answer_co_dau_phay_bat_buoc_quote():
    doc = {
        "task": "qa",
        "rows": [{"video_id": "L01_V028", "frame_idx": 3450, "answer": "Có 3 người, bao gồm nam và nữ"}],
    }
    assert list_csv(doc) == 'L01_V028,3450,"Có 3 người, bao gồm nam và nữ"\n'


def test_answer_co_xuong_dong_bat_buoc_quote():
    doc = {"task": "qa", "rows": [{"video_id": "V1", "frame_idx": 1, "answer": "Dòng 1\nDòng 2"}]}
    assert list_csv(doc) == 'V1,1,"Dòng 1\nDòng 2"\n'


def test_answer_co_carriage_return_van_phai_quote():
    """⚠️ `csv.writer` chỉ tự quote khi field chứa ký tự CÓ TRONG `lineterminator`
    — mà ta đặt `lineterminator="\\n"`, nên `\\r` ĐƠN ĐỘC lọt lưới và sinh ra
    một dấu ngắt dòng TRẦN giữa field. Trình phân tích CSV đọc vào sẽ tách đôi
    dòng đó và lệch toàn bộ các dòng sau. Nguồn `\\r` thật: dán từ Word/Excel."""
    for raw in ("Dòng 1\rDòng 2", "Dòng 1\r\nDòng 2"):
        out = list_csv({"task": "qa", "rows": [{"video_id": "V1", "frame_idx": 1, "answer": raw}]})
        assert out.count("\n") == 2, "phải là 1 dòng CSV (xuống dòng nằm trong field đã quote)"
        assert out.startswith('V1,1,"') and out.endswith('"\n'), out


def test_khoang_trang_dau_cuoi_giu_nguyen():
    """Đề: "Khoảng trắng đầu/cuối được giữ nguyên, không tự động trim"."""
    doc = {"task": "qa", "rows": [{"video_id": "V1", "frame_idx": 1, "answer": "  5  "}]}
    assert list_csv(doc) == 'V1,1,"  5  "\n'
