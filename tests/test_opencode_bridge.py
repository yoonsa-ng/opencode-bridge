"""Tests: config loud-fail, auth header shape, extraction, validation. No network, no secrets."""

import base64
import sys

sys.path.insert(0, "src")

from opencode_bridge import config as cfg
from opencode_bridge.opencode_client import (
    _basic_auth_value,
    extract_assistant_text,
    find_message_by_id,
    format_messages,
    format_sessions,
    format_single_message,
    validate_limit,
    validate_max_chars,
)


def test_require_env_missing(monkeypatch):
    monkeypatch.delenv("OPENCODE_SERVICE_PASSWORD", raising=False)
    try:
        cfg.get_service_password()
    except cfg.ConfigError:
        pass
    else:
        raise AssertionError("expected ConfigError")


def test_base_url_strips_slash(monkeypatch):
    monkeypatch.setenv("OPENCODE_BASE_URL", "https://example.test///")
    assert cfg.get_opencode_base_url() == "https://example.test"


def test_basic_auth_shape():
    # Dummy value only — never a real secret.
    val = _basic_auth_value("dummy-pw")
    assert val.startswith("Basic ")
    decoded = base64.b64decode(val.split(" ", 1)[1]).decode("utf-8")
    assert decoded == "opencode:dummy-pw"


def test_validate_limit_bounds():
    try:
        validate_limit(0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
    assert validate_limit(50) == 50


def test_extract_assistant_text_prefers_assistant():
    payload = {
        "data": [
            {"info": {"role": "user"}, "parts": [{"type": "text", "text": "hi"}]},
            {"info": {"role": "assistant"}, "parts": [{"type": "text", "text": "hello back"}]},
        ],
        "cursor": {},
    }
    assert extract_assistant_text(payload) == "hello back"


def test_format_sessions_and_messages_shape():
    sessions = {"data": [{"id": "ses_1", "title": "t", "updatedAt": "now"}], "cursor": {}}
    out = format_sessions(sessions, 50)
    assert "ses_1" in out
    messages = {
        "data": [{"info": {"role": "assistant", "id": "msg_1"}, "parts": [{"type": "text", "text": "done"}]}],
        "cursor": {},
    }
    mout = format_messages(messages, 50)
    assert "msg_1" in mout


def _sample_thread():
    return [
        {"info": {"role": "user", "id": "msg_user"}, "parts": [{"type": "text", "text": "short Q"}]},
        {
            "info": {"role": "assistant", "id": "msg_long"},
            "parts": [{"type": "text", "text": "A" * 600 + " tail-plan-body"}],
        },
    ]


def test_read_message_full_text_under_cap():
    items = _sample_thread()
    msg = find_message_by_id(items, "msg_long")
    assert msg is not None
    out = format_single_message(msg, "ses_1", 50000)
    assert "A" * 600 in out and "tail-plan-body" in out
    assert "truncated at" not in out


def test_read_message_truncation_marker():
    items = _sample_thread()
    msg = find_message_by_id(items, "msg_long")
    assert msg is not None
    out = format_single_message(msg, "ses_1", 100)
    assert "tail-plan-body" not in out
    assert out.rstrip().endswith("# truncated at 100 chars")


def test_read_message_unknown_id_errors_loudly(monkeypatch):
    import opencode_bridge.server as srv

    monkeypatch.setenv("OPENCODE_BASE_URL", "https://example.test")
    monkeypatch.setenv("OPENCODE_SERVICE_PASSWORD", "dummy-pw")
    monkeypatch.setattr(
        srv,
        "api_get",
        lambda path, params=None: {"data": _sample_thread(), "cursor": {}},
    )
    out = srv.read_message("ses_1", "msg_missing")
    assert "# status: error" in out
    assert "msg_missing" in out


def test_validate_max_chars_bounds():
    try:
        validate_max_chars(0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
    assert validate_max_chars(50000) == 50000
