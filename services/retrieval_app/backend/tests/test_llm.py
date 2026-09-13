"""Unit test cho tầng LLM — không gọi mạng.

Dùng client giả trả về response đã ghi sẵn. Mục tiêu là kiểm phần dễ hỏng nhất:
bóc JSON ra khỏi output của model, và xử lý đúng khi model trả rác.
"""
from config import settings
from core.llm.gemini import _extract_text, parse_json_block
from core.llm.rewrite import rewrite_queries


class FakeGemini(object):
    """Client giả. calls đếm số lần gọi để kiểm cache có thật sự chặn hay không."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def available(self):
        return True

    def generate(self, model, prompt, images=None, **kw):
        self.calls += 1
        return self.reply


class FakeCache(object):
    def __init__(self):
        self.data = {}

    @staticmethod
    def key(model, kind, payload):
        return "%s|%s|%s" % (model, kind, payload)

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        self.data[key] = value


# ── bóc text / JSON ──────────────────────────────────────────────────────

def test_extract_text_ghep_nhieu_part():
    data = {"candidates": [{"content": {"parts": [{"text": "a"}, {"text": "b"}]}}]}
    assert _extract_text(data) == "ab"


def test_extract_text_khi_bi_chan_boi_safety():
    # Bị safety filter chặn thì không có "content" — phải trả None chứ không nổ.
    assert _extract_text({"candidates": [{"finishReason": "SAFETY"}]}) is None
    assert _extract_text({"candidates": []}) is None
    assert _extract_text({}) is None


def test_parse_json_go_rao_code_fence():
    # Model hay bọc JSON trong ```json dù prompt đã dặn không.
    assert parse_json_block('```json\n{"queries": ["a"]}\n```') == {"queries": ["a"]}
    assert parse_json_block('```\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_tra_none_khi_khong_phai_json():
    assert parse_json_block("Sure! Here are the queries:") is None
    assert parse_json_block(None) is None


# ── rewrite ──────────────────────────────────────────────────────────────

def test_rewrite_tra_dung_danh_sach():
    g = FakeGemini('{"queries": ["a red shirt speaker", "outdoor press conference"]}')
    out = rewrite_queries("nguoi mac ao do", g, None, "m")
    assert out == ["a red shirt speaker", "outdoor press conference"]


def test_rewrite_cat_dung_n():
    g = FakeGemini('{"queries": ["a", "b", "c", "d", "e"]}')
    assert len(rewrite_queries("x", g, None, "m", n=2)) == 2


def test_rewrite_bo_chuoi_rong_va_sai_kieu():
    g = FakeGemini('{"queries": ["ok", "", "   ", 42, null]}')
    assert rewrite_queries("x", g, None, "m") == ["ok"]


def test_rewrite_tra_none_khi_model_tra_rac():
    # None để nơi gọi lùi về query gốc, không đẩy dữ liệu hỏng xuống encoder.
    assert rewrite_queries("x", FakeGemini("I cannot help"), None, "m") is None
    assert rewrite_queries("x", FakeGemini('{"wrong_key": ["a"]}'), None, "m") is None
    assert rewrite_queries("x", FakeGemini('{"queries": []}'), None, "m") is None
    assert rewrite_queries("x", FakeGemini('{"queries": "not a list"}'), None, "m") is None


def test_rewrite_cat_gemini_o_nguong_ngan():
    # Trần thời gian phải được đẩy xuống client, nếu không nó dùng GEMINI_TIMEOUT
    # (30s) và cả cơ chế lùi về model dịch trở thành vô nghĩa.
    seen = {}

    class Spy(FakeGemini):
        def generate(self, model, prompt, images=None, **kw):
            seen.update(kw)
            return self.reply

    rewrite_queries("x", Spy('{"queries": ["a"]}'), None, "m")
    assert seen["timeout"] == settings.GEMINI_REWRITE_TIMEOUT


def test_rewrite_khong_thu_lai_khi_model_tra_rac():
    # Model trả lời được nhưng sai hình dạng: hỏi lại cũng ra y hệt, chỉ tốn quota.
    g = FakeGemini("I cannot help")
    assert rewrite_queries("x", g, None, "m") is None
    assert g.calls == 1


def test_rewrite_lui_ve_model_dich_tai_cho(monkeypatch):
    # Gemini quá hạn/im hẳn -> dịch bằng model chạy trên GPU của chính máy này.
    import core.llm.rewrite as rw

    monkeypatch.setattr(rw, "translate_or_none", lambda t: "a man running on the road")
    g = FakeGemini(None)
    assert rewrite_queries("mot nguoi dang chay", g, None, "m") == ["a man running on the road"]
    assert g.calls == 1, "khong duoc thu lai Gemini truoc khi lui — retry la them 1,5s nua"


def test_ban_dich_du_phong_khong_duoc_cache(monkeypatch):
    # Cache bản thô thì câu đó vĩnh viễn dùng bản thô, kể cả sau khi Gemini khoẻ lại.
    import core.llm.rewrite as rw

    monkeypatch.setattr(rw, "translate_or_none", lambda t: "rough translation")
    c = FakeCache()
    assert rewrite_queries("q", FakeGemini(None), c, "m") == ["rough translation"]
    assert c.data == {}


def test_rewrite_tra_none_khi_ca_hai_duong_deu_hong(monkeypatch):
    import core.llm.rewrite as rw

    monkeypatch.setattr(rw, "translate_or_none", lambda t: None)
    assert rewrite_queries("q", FakeGemini(None), None, "m") is None


def test_rewrite_dung_cache_khong_goi_lai():
    g, c = FakeGemini('{"queries": ["a"]}'), FakeCache()
    assert rewrite_queries("cung mot cau", g, c, "m") == ["a"]
    assert rewrite_queries("cung mot cau", g, c, "m") == ["a"]
    assert g.calls == 1, "lan thu hai van goi API, cache khong an"


def test_cache_tach_theo_model():
    g, c = FakeGemini('{"queries": ["a"]}'), FakeCache()
    rewrite_queries("q", g, c, "model-a")
    rewrite_queries("q", g, c, "model-b")
    # Đổi model phải cho ra lượt gọi mới, không dùng lại kết quả của model cũ.
    assert g.calls == 2


def test_cache_tach_theo_n():
    g, c = FakeGemini('{"queries": ["a", "b", "c"]}'), FakeCache()
    rewrite_queries("q", g, c, "m", n=1)
    rewrite_queries("q", g, c, "m", n=3)
    assert g.calls == 2

