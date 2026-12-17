"""Unit test cho DresClient — mock httpx, không chạm mạng."""
import httpx
import pytest

from submission.dres import DresClient, DresError, infer_task_kind


class _Resp:
    def __init__(self, status_code=200, json_data=None, text=""):
        self.status_code = status_code
        self._json = json_data or {}
        self.text = text
        self.content = b"1" if json_data is not None else b""

    def json(self):
        return self._json


def _client(monkeypatch, post_calls, get_calls, post_responses, get_responses):
    c = DresClient()
    c._evaluation_id = None  # .env của máy dev có DRES_EVALUATION_ID, test dò ACTIVE thì phải bỏ

    def fake_post(url, **kw):
        post_calls.append((url, kw))
        return post_responses.pop(0)

    def fake_get(url, **kw):
        get_calls.append((url, kw))
        return get_responses.pop(0) if get_responses else _Resp(200, {"name": "T1"})

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", fake_get)
    return c


def test_submit_kis_lam_dung_login_evaluation_submit(monkeypatch):
    post_calls, get_calls = [], []
    responses_post = [
        _Resp(200, {"sessionId": "SESSION123"}),
        _Resp(200, {}),
    ]
    responses_get = [_Resp(200, [{"id": "EVAL456", "status": "ACTIVE"}])]
    c = _client(monkeypatch, post_calls, get_calls, responses_post, responses_get)

    c.submit_kis("L03_V007", 73250)

    assert post_calls[0][1]["json"] == {"username": c.username, "password": c.password}
    assert get_calls[0][1]["params"] == {"session": "SESSION123"}
    submit_url, submit_kw = post_calls[1]
    assert submit_url.endswith("/api/v2/submit/EVAL456")
    assert submit_kw["params"] == {"session": "SESSION123"}
    assert submit_kw["json"] == {
        "answerSets": [{"answers": [{"mediaItemName": "L03_V007", "start": "73250", "end": "73250"}]}]
    }


def test_submit_qa_format_dung_answer_video_time(monkeypatch):
    post_calls, get_calls = [], []
    responses_post = [_Resp(200, {"sessionId": "S"}), _Resp(200, {})]
    responses_get = [_Resp(200, [{"id": "E", "status": "ACTIVE"}])]
    c = _client(monkeypatch, post_calls, get_calls, responses_post, responses_get)

    c.submit_qa("blue", "L03_V007", 73250)

    assert post_calls[1][1]["json"] == {"answerSets": [{"answers": [{"text": "QA-blue-L03_V007-73250"}]}]}


def test_session_duoc_cache_khong_login_lai(monkeypatch):
    post_calls, get_calls = [], []
    responses_post = [_Resp(200, {"sessionId": "S"}), _Resp(200, {}), _Resp(200, {})]
    responses_get = [_Resp(200, [{"id": "E", "status": "ACTIVE"}])]
    c = _client(monkeypatch, post_calls, get_calls, responses_post, responses_get)

    c.submit_kis("V1", 1000)
    c.submit_kis("V1", 2000)

    assert sum("evaluation/list" in u for u, _ in get_calls) == 1  # chỉ lấy một lần
    assert len(post_calls) == 3  # 1 login + 2 submit


def test_login_that_bai_nem_dres_error(monkeypatch):
    c = _client(monkeypatch, [], [], [_Resp(401, {}, "bad creds")], [])
    with pytest.raises(DresError):
        c.submit_kis("V1", 1000)


def test_evaluation_id_cau_hinh_san_thi_khong_do_active(monkeypatch):
    post_calls, get_calls = [], []
    c = _client(monkeypatch, post_calls, get_calls, [_Resp(200, {"sessionId": "S"}), _Resp(200, {})], [])
    c._evaluation_id = "FORCED"

    c.submit_kis("V1", 1000)

    assert not any("evaluation/list" in u for u, _ in get_calls)
    assert post_calls[1][0].endswith("/api/v2/submit/FORCED")


def test_khong_co_evaluation_active_nem_dres_error(monkeypatch):
    post_calls, get_calls = [], []
    c = _client(
        monkeypatch, post_calls, get_calls,
        [_Resp(200, {"sessionId": "S"})],
        [_Resp(200, [{"id": "E", "status": "INACTIVE"}])],
    )
    with pytest.raises(DresError):
        c.submit_kis("V1", 1000)


def test_submit_trake_mot_answer_text_gop_frame_idx(monkeypatch):
    """TRAKE = MỘT answerSet, MỘT answer duy nhất (`text`), frame_idx GỐC nối
    bằng dấu phẩy — BTC đã xác nhận đổi format (2026-08-25), không còn N
    answers với start/end quy đổi ms như trước."""
    post_calls, get_calls = [], []
    c = _client(
        monkeypatch, post_calls, get_calls,
        [_Resp(200, {"sessionId": "S"}), _Resp(200, {})],
        [_Resp(200, [{"id": "E", "status": "ACTIVE"}])],
    )

    c.submit_trake("L02_V015", [120, 340, 580])

    assert post_calls[1][1]["json"] == {
        "answerSets": [{"answers": [{"text": "TR-L02_V015-120,340,580"}]}]
    }


def test_submit_202_khong_phai_loi(monkeypatch):
    """202 = "đã nhận, chờ giám khảo chấm tay" (task cần chấm thủ công) —
    KHÔNG phải lỗi. Trước 2026-09-03 mọi status != 200 bị coi là lỗi, nên một
    submission hợp lệ đang chờ chấm bị báo thất bại giả."""
    post_calls, get_calls = [], []
    c = _client(
        monkeypatch, post_calls, get_calls,
        [_Resp(200, {"sessionId": "S"}), _Resp(202, {"status": True, "submission": "INDETERMINATE"})],
        [_Resp(200, [{"id": "E", "status": "ACTIVE"}])],
    )

    res = c.submit_kis("V1", 1000)

    assert res["submission"] == "INDETERMINATE"


def test_submit_412_van_la_loi(monkeypatch):
    """412 = server TỪ CHỐI submission — vẫn phải nổ DresError như cũ."""
    post_calls, get_calls = [], []
    c = _client(
        monkeypatch, post_calls, get_calls,
        [_Resp(200, {"sessionId": "S"}), _Resp(412, {}, "rejected")],
        [_Resp(200, [{"id": "E", "status": "ACTIVE"}])],
    )

    with pytest.raises(DresError):
        c.submit_kis("V1", 1000)


def test_nop_trung_cung_task_bi_chan_khong_goi_dres(monkeypatch):
    post_calls, get_calls = [], []
    c = _client(
        monkeypatch, post_calls, get_calls,
        [_Resp(200, {"sessionId": "S"}), _Resp(200, {})],
        [_Resp(200, [{"id": "E", "status": "ACTIVE"}])],
    )

    c.submit_kis("V1", 1000)
    with pytest.raises(DresError):
        c.submit_kis("V1", 1000)

    assert len(post_calls) == 2  # 1 login + 1 submit, lần trùng không tới DRES


def test_cung_dap_an_task_khac_van_nop_duoc(monkeypatch):
    post_calls, get_calls = [], []
    c = _client(
        monkeypatch, post_calls, get_calls,
        [_Resp(200, {"sessionId": "S"}), _Resp(200, {}), _Resp(200, {})],
        [
            _Resp(200, [{"id": "E", "status": "ACTIVE"}]),
            _Resp(200, {"name": "kis1"}),
            _Resp(200, {"name": "kis2"}),
        ],
    )

    c.submit_kis("V1", 1000)
    c.submit_kis("V1", 1000)

    assert len(post_calls) == 3


def test_nop_loi_khong_tinh_la_da_nop(monkeypatch):
    post_calls, get_calls = [], []
    c = _client(
        monkeypatch, post_calls, get_calls,
        [_Resp(200, {"sessionId": "S"}), _Resp(412, {}, "rejected"), _Resp(200, {})],
        [_Resp(200, [{"id": "E", "status": "ACTIVE"}])],
    )

    with pytest.raises(DresError):
        c.submit_kis("V1", 1000)
    c.submit_kis("V1", 1000)

    assert len(post_calls) == 3


def test_401_login_lai_mot_lan_roi_nop(monkeypatch):
    post_calls, get_calls = [], []
    c = _client(
        monkeypatch, post_calls, get_calls,
        [_Resp(200, {"sessionId": "S1"}), _Resp(401, {}), _Resp(200, {"sessionId": "S2"}), _Resp(200, {})],
        [_Resp(200, [{"id": "E", "status": "ACTIVE"}])],
    )

    c.submit_kis("V1", 1000)

    assert post_calls[3][1]["params"] == {"session": "S2"}


def test_current_task_tra_ten_task_dang_active(monkeypatch):
    post_calls, get_calls = [], []
    c = _client(
        monkeypatch, post_calls, get_calls,
        [_Resp(200, {"sessionId": "S"})],
        [
            _Resp(200, [{"id": "E", "status": "ACTIVE"}]),
            _Resp(200, {"name": "trake2", "taskGroup": "trake", "taskType": "Temporal"}),
        ],
    )

    assert c.current_task() == "trake2"
    assert get_calls[1][0].endswith("/api/v2/client/evaluation/currentTask/E")
    assert get_calls[1][1]["params"] == {"session": "S"}


def test_current_task_loi_nem_dres_error(monkeypatch):
    post_calls, get_calls = [], []
    c = _client(
        monkeypatch, post_calls, get_calls,
        [_Resp(200, {"sessionId": "S"})],
        [_Resp(200, [{"id": "E", "status": "ACTIVE"}]), _Resp(404, {}, "not found")],
    )

    with pytest.raises(DresError):
        c.current_task()


def test_infer_task_kind_kis():
    assert infer_task_kind("vkis") == "kis"
    assert infer_task_kind("tkis") == "kis"


def test_infer_task_kind_qa():
    assert infer_task_kind("qaa") == "qa"


def test_infer_task_kind_trake():
    assert infer_task_kind("trake") == "trake"


def test_infer_task_kind_khong_nhan_ra_tra_none():
    assert infer_task_kind("mot-thu-la-nao-do") is None
    assert infer_task_kind("") is None
    assert infer_task_kind(None) is None
