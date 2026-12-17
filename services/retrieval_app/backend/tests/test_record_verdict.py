"""Unit test cho `routers.submission._record_verdict` — Mongo/DRES đều giả,
không chạm mạng/DB thật. Trọng tâm: tính năng PHỤ này không được phép làm
hỏng một lần nộp đã thành công."""
from routers.submission import _record_verdict
from submission.dres import DresError


class FakeCollection(object):
    def __init__(self):
        self.docs = {}

    def update_one(self, filt, update, upsert=False):
        self.docs[filt["_id"]] = update["$set"]

    def find(self, filt):
        return [d for d in self.docs.values() if d.get("task") == filt.get("task")]


class FakeMongo(object):
    def __init__(self):
        self.verdicts = FakeCollection()


class FakeDres(object):
    def __init__(self, task="q1", broken=False):
        self.task = task
        self.broken = broken

    def current_task(self):
        if self.broken:
            raise DresError("khong doc duoc task hien tai")
        return self.task


class FakeCtx(object):
    def __init__(self, dres, mongo):
        self.dres = dres
        self.mongo = mongo


def test_ghi_dung_task_user_verdict_va_tra_ve_verdict():
    ctx = FakeCtx(FakeDres(task="trake2"), FakeMongo())

    v = _record_verdict(ctx, "luanhh", {"status": True, "submission": "CORRECT"}, [("V1", 100)])

    assert v == "CORRECT"
    doc = ctx.mongo.verdicts.docs["trake2|V1|100"]
    assert doc == {
        "task": "trake2", "video_id": "V1", "frame_idx": 100,
        "verdict": "CORRECT", "user": "luanhh",
    }


def test_nhieu_frame_cung_mang_mot_verdict():
    ctx = FakeCtx(FakeDres(task="trake2"), FakeMongo())

    _record_verdict(ctx, "luanhh", {"submission": "WRONG"}, [("V1", 10), ("V1", 20)])

    assert ctx.mongo.verdicts.docs["trake2|V1|10"]["verdict"] == "WRONG"
    assert ctx.mongo.verdicts.docs["trake2|V1|20"]["verdict"] == "WRONG"


def test_khong_co_submission_field_tra_none_khong_ghi_gi():
    ctx = FakeCtx(FakeDres(), FakeMongo())

    assert _record_verdict(ctx, "luanhh", {"status": True}, [("V1", 100)]) is None
    assert ctx.mongo.verdicts.docs == {}


def test_dres_loi_van_tra_verdict_cho_ui_chi_khong_ghi_duoc_mongo():
    """current_task() lỗi (DRES down, không evaluation ACTIVE) — verdict vẫn
    trả về từ chính response /submit vừa nhận (không cần current_task để có
    verdict), chỉ không gắn được vào Mongo để hiện lại sau. Nộp đã thành công
    thì KHÔNG được vì lỗi ở tính năng phụ này mà báo hỏng."""
    ctx = FakeCtx(FakeDres(broken=True), FakeMongo())

    v = _record_verdict(ctx, "luanhh", {"submission": "WRONG"}, [("V1", 100)])

    assert v == "WRONG"
    assert ctx.mongo.verdicts.docs == {}


class FakeTrakeDres(FakeDres):
    def __init__(self):
        FakeDres.__init__(self, task="trake2")
        self.sent = []

    def submit_trake(self, video_id, frame_ids):
        self.sent.append("TR-%s-%s" % (video_id, ",".join(str(f) for f in frame_ids)))
        return {"submission": "WRONG"}


class FakeFrames(object):
    def count_documents(self, filt, limit=1):
        return 1


class FakeVideoMongo(FakeMongo):
    def __init__(self):
        FakeMongo.__init__(self)
        self.frames = FakeFrames()

    def get_video(self, vid):
        return {"num_keyframes": 0}


def test_submit_trake_nop_mot_frame_khi_n_lon_hon():
    """N=2 mà chỉ nộp 1 frame → `TR-V1-10`, không cần giỏ (route không nhận Basket)."""
    import asyncio
    from routers.submission import SubmitTrakeIn, submit_trake

    ctx = FakeCtx(FakeTrakeDres(), FakeVideoMongo())
    r = asyncio.run(submit_trake("luanhh", SubmitTrakeIn(video_id="V1", frame_ids=[10]), n_stages=2, ctx=ctx))

    assert r.ok and r.verdict == "WRONG"
    assert ctx.dres.sent == ["TR-V1-10"]


def test_submit_trake_thua_giai_doan_bi_chan():
    import asyncio
    import pytest
    from fastapi import HTTPException
    from routers.submission import SubmitTrakeIn, submit_trake

    ctx = FakeCtx(FakeTrakeDres(), FakeVideoMongo())
    with pytest.raises(HTTPException):
        asyncio.run(submit_trake("u", SubmitTrakeIn(video_id="V1", frame_ids=[1, 2, 3]), n_stages=2, ctx=ctx))
    assert ctx.dres.sent == []
