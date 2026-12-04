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
    payload_items,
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


def _watcher_thread(running=()):
    """One assistant message in a session; running controls the active set."""
    return [
        {"info": {"role": "assistant", "id": "msg_1"}, "parts": [{"type": "text", "text": "result body here"}]},
    ]


def _seeded_cache():
    from opencode_bridge import watch as watch_module

    cache = watch_module.WatcherCache()
    cache.track("ses_a")
    cache.update({"ses_a"}, lambda sid: _watcher_thread())
    return cache


def test_watcher_update_and_pending_token_roundtrip():
    cache = _seeded_cache()
    out = cache.pending("")
    assert "ses_a" in out and "msg_1" in out and "running" in out
    assert "result body here" in out
    token = [l for l in out.splitlines() if l.startswith("# next_token:")][0].split(":", 1)[1].strip()
    assert token.startswith("wb1-")
    out2 = cache.pending(token)
    assert "(nothing new)" in out2
    assert f"# next_token: {token}" in out2


def test_watcher_completion_bumps_seq():
    import re

    cache = _seeded_cache()
    first = cache.pending("")
    tok = [l for l in first.splitlines() if l.startswith("# next_token:")][0].split(":", 1)[1].strip()
    # Run finishes: session leaves the active set, same last message.
    cache.update(set(), lambda sid: _watcher_thread())
    out = cache.pending(tok)
    assert "ses_a" in out and "idle" in out
    new_tok = [l for l in out.splitlines() if l.startswith("# next_token:")][0].split(":", 1)[1].strip()
    assert new_tok != tok
    assert re.fullmatch(r"wb1-\d+", new_tok)


def test_watcher_last_seen_filter():
    cache = _seeded_cache()
    assert "(nothing new)" in cache.pending("", {"ses_a": "msg_1"})
    out = cache.pending("", {"ses_a": "msg_0"})
    assert "ses_a" in out
    # Unknown sessions in last_seen are ignored; untracked-by-caller sessions report.
    out2 = cache.pending("", {"ses_unknown": "msg_9"})
    assert "ses_a" in out2


def test_watcher_invalid_token_shows_all_with_note():
    cache = _seeded_cache()
    out = cache.pending("garbage")
    assert "ses_a" in out
    assert "unrecognized since_token" in out


def test_watcher_fetch_failure_keeps_snapshot():
    from opencode_bridge import watch as watch_module

    cache = watch_module.WatcherCache()
    cache.track("ses_a")

    def boom(sid):
        raise RuntimeError("net down")

    assert cache.update({"ses_a"}, boom) == 0
    assert "(nothing new)" in cache.pending("")


def test_read_messages_serves_fresh_cache_without_live_call(monkeypatch):
    import opencode_bridge.server as srv
    from opencode_bridge import watch as watch_module

    cache = watch_module.WatcherCache()
    items = [
        {"info": {"role": "assistant", "id": "msg_1"}, "parts": [{"type": "text", "text": "cached body"}]},
    ]
    cache.track("ses_1")
    cache.store_snapshot("ses_1", items)
    monkeypatch.setattr(watch_module, "get_cache", lambda: cache)

    def boom(path, params=None):
        raise AssertionError("live fetch must not happen for a fresh snapshot")

    monkeypatch.setattr(srv, "api_get", boom)
    out = srv.read_messages("ses_1", 50)
    assert "cached body" in out
    assert "# cache: fresh" in out


def test_read_messages_falls_back_to_cache_on_timeout(monkeypatch):
    import httpx

    import opencode_bridge.server as srv
    from opencode_bridge import watch as watch_module

    cache = watch_module.WatcherCache()
    items = [
        {"info": {"role": "assistant", "id": "msg_1"}, "parts": [{"type": "text", "text": "stale body"}]},
    ]
    cache.track("ses_1")
    cache.store_snapshot("ses_1", items)
    monkeypatch.setattr(watch_module, "get_cache", lambda: cache)
    # Force the snapshot to count as stale regardless of wall clock.
    monkeypatch.setattr(watch_module, "get_poll_seconds", lambda: -1)
    monkeypatch.setenv("OPENCODE_BASE_URL", "https://example.test")
    monkeypatch.setenv("OPENCODE_SERVICE_PASSWORD", "dummy-pw")

    def timeout(path, params=None):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(srv, "api_get", timeout)
    out = srv.read_messages("ses_1", 50)
    assert "stale body" in out
    assert "# cache: stale fallback" in out


def test_read_messages_auth_error_stays_loud(monkeypatch):
    import opencode_bridge.server as srv
    from opencode_bridge import watch as watch_module

    cache = watch_module.WatcherCache()
    monkeypatch.setattr(watch_module, "get_cache", lambda: cache)
    monkeypatch.setenv("OPENCODE_BASE_URL", "https://example.test")
    monkeypatch.setenv("OPENCODE_SERVICE_PASSWORD", "dummy-pw")

    def denied(path, params=None):
        raise RuntimeError("OpenCode API: unauthorized (401). Check OPENCODE_SERVICE_PASSWORD.")

    monkeypatch.setattr(srv, "api_get", denied)
    out = srv.read_messages("ses_9", 50)
    assert "# status: error" in out
    assert "401" in out


def test_read_messages_live_path_stores_snapshot(monkeypatch):
    import opencode_bridge.server as srv
    from opencode_bridge import watch as watch_module

    cache = watch_module.WatcherCache()
    monkeypatch.setattr(watch_module, "get_cache", lambda: cache)
    monkeypatch.setenv("OPENCODE_BASE_URL", "https://example.test")
    monkeypatch.setenv("OPENCODE_SERVICE_PASSWORD", "dummy-pw")
    payload = {
        "data": [
            {"info": {"role": "assistant", "id": "msg_7"}, "parts": [{"type": "text", "text": "live body"}]},
        ],
        "cursor": {},
    }
    monkeypatch.setattr(srv, "api_get", lambda path, params=None: payload)
    out = srv.read_messages("ses_1", 50)
    assert "live body" in out
    assert "# cache:" not in out
    snap = cache.snapshot_for("ses_1")
    assert snap is not None and snap[0][0]["info"]["id"] == "msg_7"


def test_pending_results_tool_answers_from_cache(monkeypatch):
    import opencode_bridge.server as srv
    from opencode_bridge import watch as watch_module

    cache = _seeded_cache()
    monkeypatch.setattr(watch_module, "get_cache", lambda: cache)
    out = srv.pending_results("")
    assert "ses_a" in out and "msg_1" in out and "# next_token:" in out
    token = [l for l in out.splitlines() if l.startswith("# next_token:")][0].split(":", 1)[1].strip()
    assert "(nothing new)" in srv.pending_results(token)


def test_payload_items_shapes():
    assert payload_items({"data": [{"a": 1}, "x"]}) == [{"a": 1}]
    assert payload_items([{"a": 1}]) == [{"a": 1}]
    assert payload_items({}) == []
