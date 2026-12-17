"""Integration test: chạy thật vào Mongo/ES/Milvus + SigLIP.

Mục tiêu không phải "gọi được API" mà là "kết quả đúng". Nên mỗi test đều kiểm
một tính chất kiểm chứng được, không chỉ kiểm status 200.
"""
import csv
import io

import pytest

from config import settings
from core.schemas import Filters, SearchRequest, Stage
from core.search import solve


def one(*queries, **kw) -> SearchRequest:
    """Một giai đoạn — dạng dùng nhiều nhất ở đây."""
    stage_kw = {k: kw.pop(k) for k in ("filters", "min_match") if k in kw}
    return SearchRequest(stages=[Stage(queries=list(queries), **stage_kw)], **kw)

pytestmark = pytest.mark.live


def test_store_dong_bo_voi_nhau(live):
    """Ba store phải xấp xỉ cùng một con số, lệch nhiều là đã trỏ nhầm instance.

    Không đòi bằng nhau tuyệt đối: pipeline ingest có thể đang chạy, và ba store
    được ghi ở ba thời điểm khác nhau nên luôn lệch nhau một nhịp. Ngưỡng 5% đủ
    chặt để bắt lỗi trỏ nhầm port (lệch 100%) mà không báo đỏ oan lúc đang nạp.
    """
    n_mongo = live.mongo.frames.count_documents({})
    n_milvus = live.milvus.row_count("%s_frames" % settings.RETRIEVER)
    assert n_mongo > 0 and n_milvus > 0
    drift = abs(n_milvus - n_mongo) / float(max(n_milvus, n_mongo))
    assert drift < 0.05, "Milvus (%d) lech Mongo (%d) %.1f%%" % (
        n_milvus, n_mongo, drift * 100
    )


def test_frame_idx_khop_file_map_keyframes_goc(live):
    """frame_idx trong DB phải khớp file gốc của ban tổ chức.

    Đây là kiểm chứng trực tiếp cho §9.1: nộp nhầm chỉ số keyframe thay vì frame
    gốc thì đúng ảnh vẫn 0 điểm.
    """
    from config import settings

    csv_path = settings.REPO_ROOT / "dataset_batch1" / "map-keyframes" / "L21_V001.csv"
    if not csv_path.exists():
        pytest.skip("Khong co file map-keyframes de doi chieu")

    with open(csv_path) as fh:
        official = [int(r["frame_idx"]) for r in csv.DictReader(fh)]

    got = sorted(
        d["frame_idx"] for d in live.mongo.frames.find({"video_id": "L21_V001"}, {"frame_idx": 1})
    )
    assert got == sorted(official)


def test_kis_tra_ve_ket_qua_co_nghia(live):
    """Truy vấn cụ thể phải ra frame thật, không rỗng, điểm giảm dần."""
    res = solve(
        one("a football match on a green field", top_k=200, limit=10),
        live,
    )
    assert res.chains, "Khong co ket qua nao"
    scores = [c.score for c in res.chains]
    assert scores == sorted(scores, reverse=True)
    for c in res.chains:
        assert c.frames[0].frame_idx >= 0
        assert c.video_id


def test_kis_frame_idx_ton_tai_that_trong_mongo(live):
    """Mọi frame_idx trả về phải tra ngược được trong Mongo.

    Nếu Milvus và Mongo lệch nhau thì API vẫn trả kết quả nhưng ảnh không hiện
    và đáp án nộp lên là frame không tồn tại.
    """
    res = solve(one("a person speaking", top_k=100, limit=5), live)
    for c in res.chains:
        doc = live.mongo.get_frame(c.video_id, c.frames[0].frame_idx)
        assert doc is not None, "Milvus tra %s:%d nhung Mongo khong co" % (
            c.video_id, c.frames[0].frame_idx
        )


def test_kis_anh_ton_tai_tren_dia(live):
    res = solve(one("a news anchor", top_k=100, limit=5), live)
    assert res.chains
    found = [live.mongo.resolve_image_path(c.video_id, c.frames[0].frame_idx) for c in res.chains]
    assert any(p is not None for p in found), "Khong anh nao giai duoc duong dan"


def test_goi_y_thu_hep_ket_qua_so_voi_mot_cau(live):
    """Thêm gợi ý vào cùng một giai đoạn phải SIẾT tập ứng viên lại.

    min_match = ceil(2/2) = 1 với 2 câu nên chưa siết; 3 câu -> 2, lúc đó frame
    chỉ khớp đúng một vế bị loại. Đây là tính chất phân biệt "gợi ý bổ sung"
    với "nối thêm chữ vào cùng một câu".

    ⚠️ top_k phải đủ SÂU. min_match>=2 đòi frame lọt top_k của hai vế cùng lúc;
    đo 2026-08-12 trên kho thật: top_k=500 cho 0 ứng viên (giao rỗng sạch),
    top_k=5000 (mặc định settings.TOP_K) cho 1.567. Đây là lý do TOP_K không
    phải tham số của UI.
    """
    mot_cau = solve(one("a news studio", top_k=5000, limit=100), live)
    ba_cau = solve(
        one("a news studio", "a presenter at a desk", "studio lighting",
            top_k=5000, limit=100),
        live,
    )
    assert mot_cau.total and ba_cau.total
    assert ba_cau.total < mot_cau.total, (ba_cau.total, mot_cau.total)


def test_loc_theo_video_id_thu_hep_dung_pham_vi(live):
    res = solve(
        one("a person", filters=Filters(video_ids=["L21_V001"]), top_k=50, limit=20),
        live,
    )
    assert res.chains
    assert {c.video_id for c in res.chains} == {"L21_V001"}


def test_ocr_mo_rong_ket_qua_chu_khong_thu_hep(live):
    """OCR là NHÁNH XẾP HẠNG, không phải bộ lọc — nó thêm frame vào kết quả.

    Đây là tính chất phân biệt late fusion với Retrieve-then-Filter cũ, và là
    thứ duy nhất kiểm được trên dữ liệu thật mà không cần ground truth. Dưới
    kiến trúc cũ khẳng định này sai theo đúng chiều ngược lại (total chỉ có thể
    giảm), nên test này đỏ ngay nếu ai đó nối OCR về làm bộ lọc.
    """
    base = solve(one("a person", top_k=300, limit=100), live)
    fused = solve(
        one("a person", filters=Filters(ocr="HTV9"), top_k=300, limit=100), live
    )
    assert fused.total >= base.total

    added = {(c.video_id, c.frames[0].frame_idx) for c in fused.chains} - {
        (c.video_id, c.frames[0].frame_idx) for c in base.chains
    }
    # Frame mới xuất hiện phải là frame CÓ chữ đó — nếu không thì nhánh OCR đang
    # trả về nhiễu chứ không phải kết quả khớp.
    for video_id, frame_idx in list(added)[:5]:
        doc = live.mongo.get_frame(video_id, frame_idx) or {}
        blob = (doc.get("ocr_text", "") + doc.get("ocr_api", "")).upper()
        assert "HTV" in blob, (video_id, frame_idx, blob[:120])


def test_giao_chu_khong_phai_hop(live):
    """min_match=2 phải GIAO hai tập, không phải hợp.

    Khoá bằng tính chất số lượng thay vì so từng frame: `limit` chặn ở 100 nên
    không lấy được trọn hai tập để so trực tiếp, nhưng giao thì không bao giờ
    lớn hơn tập nhỏ nhất, còn hợp (min_match=1) thì gần gấp đôi — đo được
    4.988 + 4.986 -> hợp 9.862. Nối min_match về 1 là test này đỏ ngay.
    """
    a, b = "a green sports field", "an aerial view from a helicopter"
    chi_a = solve(one(a, top_k=5000, limit=1), live)
    chi_b = solve(one(b, top_k=5000, limit=1), live)
    giao = solve(one(a, b, top_k=5000, min_match=2, limit=1), live)
    hop = solve(one(a, b, top_k=5000, min_match=1, limit=1), live)

    assert giao.total <= min(chi_a.total, chi_b.total)
    assert hop.total > giao.total


def test_chain_tra_chuoi_dung_so_giai_doan_va_dung_thu_tu(live):
    res = solve(
        SearchRequest(
            stages=[
                Stage(queries=["a wide shot of a street"]),
                Stage(queries=["a close-up of a person"]),
                Stage(queries=["a news studio"]),
            ],
            # top_k phải đủ lớn để cùng một video có ứng viên ở CẢ ba giai đoạn.
            # Corpus càng nhiều video thì ứng viên càng trải mỏng, top_k nhỏ sẽ
            # không video nào đủ ba giai đoạn và DP trả rỗng.
            top_k=5000,
            limit=5,
        ),
        live,
    )
    assert res.chains, "chain search khong tim duoc chuoi nao"
    for chain in res.chains:
        assert len(chain.frames) == 3
        assert len(chain.image_urls) == 3
        idxs = [f.frame_idx for f in chain.frames]
        assert idxs == sorted(idxs), "chuoi khong tang dan: %s" % idxs
        assert len({f.video_id for f in chain.frames}) == 1


def test_luong_gio_dap_an_den_file_csv(live):
    """End-to-end tầng nộp: tìm -> thêm 2 ứng viên vào giỏ -> validate từng cái -> xuất CSV cả hai."""
    from submission import export, validate
    from submission.basket import Basket

    b = Basket(live.mongo)
    qid = "__test_e2e__"
    b.set_task_type(qid, "kis")

    res = solve(one("a green sports field", top_k=100, limit=3), live)
    assert len(res.chains) >= 2

    first, second = res.chains[0].frames[0], res.chains[1].frames[0]
    b.add_item(qid, first.video_id, first.frame_idx)
    # Nhiều ứng viên cùng lúc — giỏ không còn thay hẳn nữa, cộng dồn được.
    doc = b.add_item(qid, second.video_id, second.frame_idx)
    items = [{k: v for k, v in it.items() if k != "added_at"} for it in doc["items"]]
    assert items == [
        {"video_id": first.video_id, "frame_idx": first.frame_idx},
        {"video_id": second.video_id, "frame_idx": second.frame_idx},
    ]

    for it in doc["items"]:
        issues = validate.validate("kis", it, live.mongo)
        assert not validate.blocking(issues), [str(i) for i in issues]

    csv_text = export.to_csv("kis", doc["items"])
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert len(rows[0]) == 2
    assert int(rows[0][1]) >= 0

    b.clear(qid)  # dọn — set_task_type không còn xoá item/items từ 2026-08-21


def test_doc_frame_goc_tu_mp4(live):
    """Đọc frame KHÔNG phải keyframe trực tiếp từ mp4 — phần quyết định điểm temporal."""
    from core import video as video_util

    total = video_util.frame_count("L21_V001")
    if total is None:
        pytest.skip("Khong co file mp4 de kiem tra")
    assert total > 30000

    # 12345 gần như chắc chắn không phải keyframe (chỉ có 307 keyframe trên 37.716 frame).
    frames = video_util.read_frames("L21_V001", [12345])
    assert frames and frames[0][0] == 12345
    assert frames[0][1][:2] == b"\xff\xd8"  # magic number của JPEG


def test_neighbor_indices_cat_ve_bien_video(live):
    from core import video as video_util

    total = video_util.frame_count("L21_V001")
    if total is None:
        pytest.skip("Khong co file mp4")
    idxs = video_util.neighbor_indices(total - 5, before=100, after=100, step=1, total=total)
    assert max(idxs) <= total - 1
    assert min(idxs) >= 0


def test_nap_nen_lam_am_cache_cua_so_frame(live):
    """warm_window() phải nạp cả lưới vào cache, và nạp NỀN chứ không chặn.

    Đây là chỗ chậm nhất khi dùng: mở một candidate là trình duyệt xin 25 ảnh.
    Nạp trong request thì ảnh đầu chờ hơn 1s mới hiện; nạp nền thì ảnh hiện dần
    mà vẫn được lợi cache.
    """
    import time

    from core import video as video_util

    video_id = "L21_V001"
    if video_util.video_path(video_id) is None:
        pytest.skip("Khong co file mp4")

    video_util._THUMB_CACHE.clear()
    center, window, step = 20000, 120, 10
    idxs = video_util.neighbor_indices(center, window, window, step, video_util.frame_count(video_id))

    t0 = time.time()
    video_util.warm_window(video_id, idxs)
    submit = time.time() - t0
    # Phải trả về gần như tức thì; nếu chặn thì nó đã decode ngay trong luồng gọi.
    assert submit < 0.05, "warm_window chan luong goi (%.2fs)" % submit

    deadline = time.time() + 30
    thumb = lambda i: video_util._thumb_get((video_id, i, video_util.settings.THUMB_WIDTH))
    while time.time() < deadline and any(thumb(i) is None for i in idxs):
        time.sleep(0.2)

    cached = sum(1 for i in idxs if thumb(i) is not None)
    print("\n[warm] nap nen xong %d/%d anh" % (cached, len(idxs)))
    assert cached == len(idxs), "Nap nen thieu anh"

    t0 = time.time()
    for i in idxs:
        assert video_util.get_grid_thumb(video_id, i)
    print("[warm] doc %d anh tu cache: %.3fs" % (len(idxs), time.time() - t0))
    assert time.time() - t0 < 0.1


def test_cache_khong_phinh_vo_han(live):
    from core import video as video_util

    video_util._CACHE.clear()
    video_util._cache_put([("V%d" % i, i, b"x") for i in range(video_util._CACHE_MAX + 50)])
    assert len(video_util._CACHE) == video_util._CACHE_MAX
