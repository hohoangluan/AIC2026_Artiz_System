"""Unit test cho tầng LLM — không gọi mạng.

Dùng client giả trả về response đã ghi sẵn. Mục tiêu là kiểm phần dễ hỏng nhất:
bóc JSON ra khỏi output của model, và xử lý đúng khi model trả rác.
"""
from core.llm.gemini import _extract_text, parse_json_block
from core.llm.rewrite import rewrite_queries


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


# ── rewrite (chỉ còn model dịch tại chỗ, Gemini đã bỏ 2026-09-18) ────────

def test_rewrite_tra_ban_dich(monkeypatch):
    import core.llm.rewrite as rw

    monkeypatch.setattr(rw, "translate_or_none", lambda t: "a man running on the road")
    assert rewrite_queries("mot nguoi dang chay") == ["a man running on the road"]


def test_rewrite_tra_none_khi_dich_hong(monkeypatch):
    # None để nơi gọi lùi về query gốc, không đẩy chuỗi rỗng xuống encoder.
    import core.llm.rewrite as rw

    for bad in (None, ""):
        monkeypatch.setattr(rw, "translate_or_none", lambda t, bad=bad: bad)
        assert rewrite_queries("q") is None
