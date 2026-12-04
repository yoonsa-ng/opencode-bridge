"""opencode-bridge MCP server: five OpenCode tools + HTTP/stdio transports.

Tools: list_sessions, read_messages, send_prompt, create_session, interrupt.
Plus `ping` (connector probe).

Transports:
  - stdio (local debug): no token needed (local pipe by definition).
  - streamable HTTP (primary): bound to 127.0.0.1, tunnel in front.
    Every request to /mcp requires Authorization: Bearer
    <BRIDGE_AUTH_TOKEN>; missing/wrong -> 401 before any MCP handling.

OpenCode calls use HTTP Basic auth (user `opencode`, password from
OPENCODE_SERVICE_PASSWORD) against OPENCODE_BASE_URL.
"""

from __future__ import annotations

import hmac
import logging
import os
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from . import config
from .opencode_client import (
    WAIT_TIMEOUT_SECONDS,
    api_get,
    api_post,
    extract_assistant_text,
    find_message_by_id,
    format_messages,
    format_sessions,
    format_single_message,
    validate_limit,
    validate_max_chars,
)

logger = logging.getLogger(__name__)

mcp = FastMCP(
    "opencode-bridge",
    instructions=(
        "Thin bridge to this machine's OpenCode. Tools: list_sessions, "
        "read_messages, send_prompt, create_session, interrupt. "
        "send_prompt waits up to 600s for completion and returns the final "
        "assistant text. Failures are loud."
    ),
)

# Allow loopback through FastMCP's DNS-rebinding guard, plus an optional
# public hostname for the tunnel in front of this bridge.
try:
    ts = mcp.settings.transport_security
    if ts is not None:
        hosts = set(ts.allowed_hosts or [])
        hosts.update(["127.0.0.1:*", "localhost:*", "[::1]:*"])
        extra_host = os.getenv("BRIDGE_PUBLIC_HOST")
        if extra_host:
            hosts.add(extra_host)
            hosts.add(f"{extra_host}:*")
        ts.allowed_hosts = sorted(hosts)
        origins = set(ts.allowed_origins or [])
        extra_origin = os.getenv("BRIDGE_PUBLIC_ORIGIN")
        if extra_origin:
            origins.add(extra_origin)
        ts.allowed_origins = sorted(origins)
except Exception:
    pass


def _tool_error(source: str, e: Exception) -> str:
    # Fail loudly with the raw error — no silent fallbacks. Never include secrets.
    import httpx

    if isinstance(e, httpx.HTTPError):
        detail = f"{type(e).__name__}: {e}"
    else:
        detail = f"{type(e).__name__}: {e}"
    return f"# source: {source}\n# status: error\n# error: {detail}\n"


# ---------------------------------------------------------------- tools ---


@mcp.tool()
def ping() -> str:
    """Probe: proves the connector reaches THIS server. No auth data."""
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).isoformat()
    return f"# pong\n# server: opencode-bridge\n# time: {now}\n"


@mcp.tool()
def list_sessions(
    limit: Annotated[int, Field(ge=1, le=200, description="Max sessions to return")] = 50,
) -> str:
    """List OpenCode sessions, newest first."""
    try:
        validate_limit(limit)
    except ValueError as e:
        return _tool_error("list_sessions", e)
    try:
        # Fail fast if OpenCode creds are absent — correct behavior per spec.
        config.get_opencode_base_url()
        config.get_service_password()
        payload = api_get("/api/session", params={"limit": str(limit), "order": "desc"})
        return format_sessions(payload, limit)
    except Exception as e:  # noqa: BLE001 — must surface raw error
        return _tool_error("list_sessions", e)


@mcp.tool()
def read_messages(
    session_id: Annotated[str, Field(description="OpenCode session ID (ses_...)")],
    limit: Annotated[int, Field(ge=1, le=200, description="Max messages to return")] = 50,
) -> str:
    """Read a session's messages."""
    try:
        validate_limit(limit)
        if not session_id:
            raise ValueError("session_id is required")
    except ValueError as e:
        return _tool_error("read_messages", e)
    try:
        config.get_opencode_base_url()
        config.get_service_password()
        payload = api_get(
            f"/api/session/{session_id}/message",
            params={"limit": str(limit), "order": "desc"},
        )
        return format_messages(payload, limit)
    except Exception as e:  # noqa: BLE001
        return _tool_error("read_messages", e)


@mcp.tool()
def read_message(
    session_id: Annotated[str, Field(description="OpenCode session ID (ses_...)")],
    message_id: Annotated[str, Field(description="Message ID to fetch in full")],
    max_chars: Annotated[int, Field(ge=1, le=200000, description="Max chars before truncation")] = 50000,
) -> str:
    """Fetch one message in full (any role). Truncates past max_chars with a marker."""
    try:
        validate_max_chars(max_chars)
        if not session_id:
            raise ValueError("session_id is required")
        if not message_id:
            raise ValueError("message_id is required")
    except ValueError as e:
        return _tool_error("read_message", e)
    try:
        config.get_opencode_base_url()
        config.get_service_password()
        # Same fetch as read_messages, then pick one by ID.
        payload = api_get(
            f"/api/session/{session_id}/message",
            params={"limit": "200", "order": "desc"},
        )
        items = payload.get("data", []) if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            items = []
        msg = find_message_by_id(items, message_id)
        if msg is None:
            raise ValueError(
                f"no message with id {message_id!r} in session {session_id} "
                f"(checked {len(items)} messages)"
            )
        return format_single_message(msg, session_id, max_chars)
    except Exception as e:  # noqa: BLE001
        return _tool_error("read_message", e)


@mcp.tool()
def create_session(
    title: Annotated[str, Field(description="Title for the new session")] = "",
) -> str:
    """Create a new OpenCode session."""
    try:
        config.get_opencode_base_url()
        config.get_service_password()
        body: dict = {}
        if title:
            body["title"] = title
        payload = api_post("/api/session", payload=body)
        if isinstance(payload, dict):
            data = payload.get("data", payload)
        else:
            data = payload
        if isinstance(data, dict):
            sid = data.get("id", "?")
            stitle = data.get("title", "")
            return f"# session created\n# id: {sid}\n# title: {stitle}\n"
        return f"# session created\n# payload: {data}\n"
    except Exception as e:  # noqa: BLE001
        return _tool_error("create_session", e)


@mcp.tool()
def interrupt(
    session_id: Annotated[str, Field(description="OpenCode session ID (ses_...)")],
) -> str:
    """Stop a running session's agent."""
    try:
        if not session_id:
            raise ValueError("session_id is required")
        config.get_opencode_base_url()
        config.get_service_password()
        payload = api_post(f"/api/session/{session_id}/interrupt", payload={})
        interrupted = None
        if isinstance(payload, dict):
            interrupted = payload.get("interrupted")
        return f"# interrupt\n# session: {session_id}\n# interrupted: {interrupted}\n"
    except Exception as e:  # noqa: BLE001
        return _tool_error("interrupt", e)


@mcp.tool()
def send_prompt(
    session_id: Annotated[str, Field(description="OpenCode session ID (ses_...)")],
    text: Annotated[str, Field(description="Prompt text to send")],
    agent: Annotated[str, Field(description="Agent @-mention, e.g. plan")] = "plan",
) -> str:
    """Send a prompt, wait up to 600s for completion, return final assistant text.

    POST /prompt only queues the message, so this waits via
    POST /experimental/session/{id}/wait then reads back the reply.
    On timeout the run keeps going server-side — poll read_messages.
    """
    try:
        if not session_id:
            raise ValueError("session_id is required")
        if not text:
            raise ValueError("text is required")
        config.get_opencode_base_url()
        config.get_service_password()
    except (ValueError, config.ConfigError) as e:
        return _tool_error("send_prompt", e)
    try:
        body: dict = {"text": text}
        # v2 prompt body has no single `agent` field; `agents[]` records
        # @-mentions (e.g. @plan) that suggest which agent the model uses.
        # Verified approach: send the mention, retry plain on 400.
        if agent:
            body["agents"] = [{"name": agent}]
        try:
            api_post(f"/api/session/{session_id}/prompt", payload=body)
        except Exception as first_e:  # noqa: BLE001
            msg = str(first_e)
            if agent and ("400" in msg or "agents" in msg.lower()):
                del body["agents"]
                api_post(f"/api/session/{session_id}/prompt", payload=body)
            else:
                raise
        # Wait for the agent to go idle. 204 = done. This blocks up to 600s.
        try:
            api_post(
                f"/api/experimental/session/{session_id}/wait",
                payload={},
                timeout=WAIT_TIMEOUT_SECONDS + 20.0,
            )
        except Exception as wait_e:  # noqa: BLE001
            return (
                "# source: send_prompt\n# status: timeout\n"
                f"# error: {type(wait_e).__name__}: {wait_e}\n"
                "# note: prompt keeps running server-side; "
                "poll read_messages or call interrupt.\n"
            )
        payload = api_get(
            f"/api/session/{session_id}/message",
            params={"limit": "20", "order": "desc"},
        )
        final_text = extract_assistant_text(payload)
        return f"# reply\n# session: {session_id}\n\n{final_text}\n"
    except Exception as e:  # noqa: BLE001
        return _tool_error("send_prompt", e)


# ------------------------------------------------------- HTTP routes ---


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> Response:
    return JSONResponse({"status": "ok", "server": "opencode-bridge"})


def _expected_token() -> str | None:
    return os.getenv("BRIDGE_AUTH_TOKEN")


def http_app_with_auth():
    """Starlette app: /mcp behind Bearer auth, /health open."""
    from starlette.middleware.base import BaseHTTPMiddleware

    app = mcp.streamable_http_app()

    class RequireToken(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            path = request.url.path
            if path == "/health" or path.startswith("/.well-known"):
                return await call_next(request)
            expected = _expected_token()
            if not expected:
                return JSONResponse(
                    {"status": "error", "message": "server misconfigured: no auth token"},
                    status_code=500,
                )
            auth = request.headers.get("authorization", "")
            if not hmac.compare_digest(auth, f"Bearer {expected}"):
                return JSONResponse({"status": "error", "message": "unauthorized"}, status_code=401)
            return await call_next(request)

    app.add_middleware(RequireToken)
    return app


def serve_http(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve streamable HTTP with bearer auth. Fails loudly without a token."""
    if not os.getenv("BRIDGE_AUTH_TOKEN"):
        raise config.ConfigError("BRIDGE_AUTH_TOKEN env var must be set to serve HTTP.")
    # Fail fast when OpenCode wiring is absent — loud is correct per spec.
    config.get_opencode_base_url()
    config.get_service_password()
    import uvicorn

    app = http_app_with_auth()
    uvicorn.run(app, host=host, port=port, log_level="info")


def serve_stdio() -> None:
    from dotenv import load_dotenv

    load_dotenv(override=False)
    mcp.run(transport="stdio")
