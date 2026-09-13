"""Unit test cho nhánh Read API trong retrieve_per_query — phạm vi đúng MỘT
video_id thì đi qua Read API, 0/≥2 video hoặc Read API lỗi thì lùi về Milvus
tại chỗ. Phạm vi là của cả GIAI ĐOẠN nên áp cho mọi câu trong lời gọi.
Không chạm mạng: cả milvus lẫn read_api đều là stub.
"""
from core.read_api import ReadApiError
from core.retrieval import retrieve_per_query
from core.schemas import FrameRef


class _Encoder:
    name = "siglip"
    collection = "siglip_frames"

    def encode_text(self, texts):
        return [[0.0]] * len(texts)


class _Milvus:
    def __init__(self):
        self.calls = []

    def search(self, collection, vector, top_k, video_ids=None):
        self.calls.append(video_ids)
        return [(FrameRef(video_id="MILVUS", frame_idx=1), 0.5)]


class _ReadApi:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def search_vector(self, model, vector, video_id, top_k):
        self.calls.append((model, video_id))
        if self.fail:
            raise ReadApiError("boom")
        return [(FrameRef(video_id=video_id, frame_idx=2), 0.9)]


def test_dung_mot_video_thi_di_qua_read_api():
    milvus, read_api = _Milvus(), _ReadApi()
    out = retrieve_per_query(
        _Encoder(), milvus, ["q"], top_k=10, video_ids=["V1"], read_api=read_api
    )
    assert read_api.calls == [("siglip", "V1")]
    assert milvus.calls == []
    assert out == [[(FrameRef(video_id="V1", frame_idx=2), 0.9)]]


def test_khong_video_nao_thi_van_qua_milvus():
    milvus, read_api = _Milvus(), _ReadApi()
    retrieve_per_query(_Encoder(), milvus, ["q"], top_k=10, video_ids=None, read_api=read_api)
    assert read_api.calls == []
    assert milvus.calls == [None]


def test_hai_video_tro_len_thi_van_qua_milvus():
    milvus, read_api = _Milvus(), _ReadApi()
    retrieve_per_query(
        _Encoder(), milvus, ["q"], top_k=10, video_ids=["V1", "V2"], read_api=read_api
    )
    assert read_api.calls == []
    assert milvus.calls == [["V1", "V2"]]


def test_read_api_loi_thi_lui_ve_milvus_khong_vo_ca_luot_tim():
    milvus, read_api = _Milvus(), _ReadApi(fail=True)
    out = retrieve_per_query(
        _Encoder(), milvus, ["q"], top_k=10, video_ids=["V1"], read_api=read_api
    )
    assert read_api.calls == [("siglip", "V1")]
    assert milvus.calls == [["V1"]]
    assert out == [[(FrameRef(video_id="MILVUS", frame_idx=1), 0.5)]]


def test_khong_truyen_read_api_thi_hanh_vi_nhu_cu():
    milvus = _Milvus()
    retrieve_per_query(_Encoder(), milvus, ["q"], top_k=10, video_ids=["V1"])
    assert milvus.calls == [["V1"]]
