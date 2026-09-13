"""Test phán quyết DRES. Mongo thật (ghi vào doc riêng, không đụng dữ liệu
ingest) — cùng khuôn `test_basket.py`."""
import pytest

from submission.verdicts import Verdicts

pytestmark = pytest.mark.live

TASK = "__test_verdicts_task__"


@pytest.fixture
def verdicts(live):
    v = Verdicts(live.mongo)
    v.col.delete_many({"task": TASK})
    yield v
    v.col.delete_many({"task": TASK})


def test_record_roi_list_tra_dung_du_lieu(verdicts):
    verdicts.record(TASK, "luanhh", "WRONG", [("V1", 100)])
    out = verdicts.list(TASK)
    assert out == [{"video_id": "V1", "frame_idx": 100, "verdict": "WRONG", "user": "luanhh"}]


def test_record_nhieu_frame_cung_mot_phan_quyet(verdicts):
    """TRAKE nộp N giai đoạn trong một lần gọi /submit — cả N frame cùng mang
    đúng phán quyết của lần nộp đó."""
    verdicts.record(TASK, "luanhh", "CORRECT", [("V1", 10), ("V1", 20), ("V1", 30)])
    out = {(d["video_id"], d["frame_idx"]): d["verdict"] for d in verdicts.list(TASK)}
    assert out == {("V1", 10): "CORRECT", ("V1", 20): "CORRECT", ("V1", 30): "CORRECT"}


def test_nop_lai_cung_frame_thi_phan_quyet_moi_de_cai_cu(verdicts):
    verdicts.record(TASK, "luanhh", "WRONG", [("V1", 100)])
    verdicts.record(TASK, "luanhh", "CORRECT", [("V1", 100)])
    out = verdicts.list(TASK)
    assert out == [{"video_id": "V1", "frame_idx": 100, "verdict": "CORRECT", "user": "luanhh"}]


def test_khoa_theo_task_khong_lan_sang_task_khac(verdicts):
    other_task = TASK + "_other"
    verdicts.col.delete_many({"task": other_task})
    verdicts.record(TASK, "luanhh", "WRONG", [("V1", 100)])
    verdicts.record(other_task, "luanhh", "CORRECT", [("V1", 100)])
    try:
        assert verdicts.list(TASK)[0]["verdict"] == "WRONG"
        assert verdicts.list(other_task)[0]["verdict"] == "CORRECT"
    finally:
        verdicts.col.delete_many({"task": other_task})


def test_list_task_khong_ton_tai_tra_rong(verdicts):
    assert verdicts.list(TASK + "_khong_ton_tai") == []
