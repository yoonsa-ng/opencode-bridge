"""OpenCode v2 HTTP client over Basic auth. Never logs credentials."""

from __future__ import annotations

import base64

import httpx

from . import config

# POST /experimental/session/{id}/wait blocks until idle; allow the full
# 600s tool wait plus headroom for the prompt + read-back calls.
WAIT_TIMEOUT_SECONDS = 600.0
DEFAULT_TIMEOUT_SECONDS = 30.0


def _basic_auth_value(password: str) -> str:
    raw = f"opencode:{password}".encode("utf-8")
    return "Basic " + base64.b64encode(raw).decode("ascii")


def _headers(password: str) -> dict[str, str]:
    return {
        "Authorization": _basic_auth_value(password),
        "Content-Type": "application/json",
    }


def _client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout)


def api_get(path: str, params: dict | None = None) -> dict | list:
    base = config.get_opencode_base_url()
    password = config.get_service_password()
    with _client(DEFAULT_TIMEOUT_SECONDS) as client:
        resp = client.get(f"{base}{path}", headers=_headers(password), params=params)
    if resp.status_code == 401:
        raise RuntimeError("OpenCode API: unauthorized (401). Check OPENCODE_SERVICE_PASSWORD.")
    if resp.status_code == 404:
        raise RuntimeError(f"OpenCode API: not found (404) for {path}.")
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, payload: dict, params: dict | None = None, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> dict | list | None:
    base = config.get_opencode_base_url()
    password = config.get_service_password()
    with _client(timeout) as client:
        resp = client.post(f"{base}{path}", headers=_headers(password), params=params, json=payload)
    if resp.status_code == 401:
        raise RuntimeError("OpenCode API: unauthorized (401). Check OPENCODE_SERVICE_PASSWORD.")
    if resp.status_code == 404:
        raise RuntimeError(f"OpenCode API: not found (404) for {path}.")
    if resp.status_code == 204:
        return None
    resp.raise_for_status()
    if not resp.content:
        return None
    return resp.json()


def payload_items(payload: dict | list) -> list:
    """Return the message/session dicts from a list payload ({data: [...]} or bare)."""
    if isinstance(payload, dict):
        items = payload.get("data", [])
    elif isinstance(payload, list):
        items = payload
    else:
        items = []
    return [m for m in items if isinstance(m, dict)]


def validate_limit(limit: int, maximum: int = 200) -> int:
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError(f"limit must be an integer, got {limit!r}")
    if limit < 1 or limit > maximum:
        raise ValueError(f"limit must be 1..{maximum}, got {limit}")
    return limit


def validate_max_chars(max_chars: int, maximum: int = 200000) -> int:
    if not isinstance(max_chars, int) or isinstance(max_chars, bool):
        raise ValueError(f"max_chars must be an integer, got {max_chars!r}")
    if max_chars < 1 or max_chars > maximum:
        raise ValueError(f"max_chars must be 1..{maximum}, got {max_chars}")
    return max_chars


def get_message_id(msg: dict) -> str | None:
    """Return a message's ID across known shapes, or None."""
    if not isinstance(msg, dict):
        return None
    info = msg.get("info")
    if isinstance(info, dict) and isinstance(info.get("id"), str):
        return info["id"]
    val = msg.get("id")
    return val if isinstance(val, str) else None


def get_message_role(msg: dict) -> str:
    """Return a message's role across known shapes, or '?'."""
    if not isinstance(msg, dict):
        return "?"
    info = msg.get("info")
    if isinstance(info, dict):
        role = info.get("role") or info.get("type")
        if isinstance(role, str) and role:
            return role
    for key in ("role", "type"):
        val = msg.get(key)
        if isinstance(val, str) and val:
            return val
    return "?"


def message_text(msg: dict) -> str | None:
    """Return a single message's full text content (any role), or None."""
    if not isinstance(msg, dict):
        return None
    # Common shapes: {parts: [...]}, {info: {...}, parts: [...]}, {content: [...]}
    parts = msg.get("parts") or msg.get("content") or []
    texts: list[str] = []
    if isinstance(parts, list):
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
    if texts:
        return "\n".join(texts)
    # Fallback: direct text fields some versions emit.
    for key in ("text", "content"):
        val = msg.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def find_message_by_id(items: list, message_id: str) -> dict | None:
    """Find one message by ID. Returns None when absent."""
    for msg in items:
        if isinstance(msg, dict) and get_message_id(msg) == message_id:
            return msg
    return None


def format_single_message(msg: dict, session_id: str, max_chars: int) -> str:
    """Format one message in full, truncating past max_chars with a marker."""
    mid = get_message_id(msg) or "?"
    role = get_message_role(msg)
    text = message_text(msg)
    if not text:
        import json

        text = json.dumps(msg)[:2000]
    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
    lines = [f"# message", f"# session: {session_id}", f"# id: {mid}", f"# role: {role}", ""]
    lines.append(text)
    if truncated:
        lines.append(f"# truncated at {max_chars} chars")
    return "\n".join(lines) + "\n"


def extract_assistant_text(messages_payload: dict | list) -> str:
    """Return the last assistant message's text from a message-list payload.

    Handles both SessionMessagesResponse ({data: [...]}) and bare lists.
    Each message is expected to carry parts like [{type: 'text', text: ...}].
    Falls back to a compact JSON dump when no text part is found.
    """
    import json

    if isinstance(messages_payload, dict):
        items = messages_payload.get("data", [])
    elif isinstance(messages_payload, list):
        items = messages_payload
    else:
        return "(no messages)"

    if not items:
        return "(no messages)"

    def _message_text(msg: dict) -> str | None:
        return message_text(msg)

    def _is_assistant(msg: dict) -> bool:
        if not isinstance(msg, dict):
            return False
        info = msg.get("info")
        if isinstance(info, dict):
            role = str(info.get("role", "")).lower()
            if role == "assistant":
                return True
            msg_type = str(info.get("type", "")).lower()
            if msg_type == "assistant":
                return True
        for key in ("role", "type"):
            val = msg.get(key)
            if isinstance(val, str) and val.lower() == "assistant":
                return True
        return False

    for msg in reversed(items):
        if _is_assistant(msg):
            text = _message_text(msg)
            if text:
                return text
    # No assistant message: return the last message with any text.
    for msg in reversed(items):
        text = _message_text(msg)
        if text:
            return text
    return json.dumps(items[-1])[:2000]


def format_sessions(sessions_payload: dict | list, limit: int) -> str:
    """Format a session-list payload as a compact readable block."""
    import json

    if isinstance(sessions_payload, dict):
        items = sessions_payload.get("data", [])
    elif isinstance(sessions_payload, list):
        items = sessions_payload
    else:
        items = []
    lines = [f"# sessions: {len(items)} (limit {limit})"]
    for s in items[:limit]:
        if not isinstance(s, dict):
            continue
        sid = s.get("id", "?")
        title = s.get("title", "")
        updated = s.get("updatedAt") or s.get("time", {}).get("updated", "") if isinstance(s.get("time"), dict) else s.get("updatedAt", "")
        lines.append(f"- {sid} | {title} | {updated}")
    if not items:
        lines.append("(no sessions)")
        return "\n".join(lines) + "\n"
    # Keep output bounded; full objects are one read_messages away.
    _ = json  # avoid unused-import churn if trimmed later
    return "\n".join(lines) + "\n"


def format_messages(messages_payload: dict | list, limit: int) -> str:
    """Format a message-list payload as a compact readable block."""
    if isinstance(messages_payload, dict):
        items = messages_payload.get("data", [])
    elif isinstance(messages_payload, list):
        items = messages_payload
    else:
        items = []
    lines = [f"# messages: {len(items)} (limit {limit})"]
    for m in items[-limit:] if limit < len(items) else items:
        if not isinstance(m, dict):
            continue
        info = m.get("info", {}) if isinstance(m.get("info"), dict) else {}
        role = info.get("role") or m.get("role") or "?"
        mid = info.get("id") or m.get("id") or "?"
        text = extract_assistant_text([m])
        snippet = text.replace("\n", " ")[:300]
        lines.append(f"- [{role}] {mid}: {snippet}")
    if not items:
        lines.append("(no messages)")
    return "\n".join(lines) + "\n"
