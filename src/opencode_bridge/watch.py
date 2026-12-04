"""Background watcher: track sessions, cache latest state, serve tools fast.

Poll-based: every WATCH_POLL_SECONDS (default 12s) the watcher fetches
/api/session/active plus recent messages for tracked sessions and records
what changed. (The v2 /api/event stream uses an experimental space-sync
protocol, so polling the stable endpoints is the robust choice here.)

Threading: the watcher runs in a daemon thread started with the server;
tools run in other threads. All shared state lives in WatcherCache behind
one lock. pending_results answers purely from memory in microseconds and
must never block on OpenCode.
"""

from __future__ import annotations

import logging
import os
import threading
import time

from .opencode_client import (
    get_message_id,
    get_message_role,
    message_text,
    payload_items,
)

logger = logging.getLogger(__name__)

POLL_SECONDS_DEFAULT = 12.0
POLL_SECONDS_MIN = 5.0
POLL_SECONDS_MAX = 120.0
TRACK_LIMIT = 200
SNAPSHOT_MESSAGES = 50
PREVIEW_CHARS = 200
TOKEN_PREFIX = "wb1-"


def get_poll_seconds() -> float:
    """Poll interval from env, clamped to a sane range."""
    try:
        raw = float(os.getenv("WATCH_POLL_SECONDS", str(POLL_SECONDS_DEFAULT)))
    except (TypeError, ValueError):
        return POLL_SECONDS_DEFAULT
    return min(max(raw, POLL_SECONDS_MIN), POLL_SECONDS_MAX)


def parse_token(since_token: str) -> int:
    """Extract the sequence number from an opaque token. Garbage means 0."""
    if isinstance(since_token, str) and since_token.startswith(TOKEN_PREFIX):
        try:
            seq = int(since_token[len(TOKEN_PREFIX):])
        except ValueError:
            return 0
        return seq if seq >= 0 else 0
    return 0


def make_token(seq: int) -> str:
    return f"{TOKEN_PREFIX}{seq}"


def _summarize(items: list) -> tuple[str | None, str, str]:
    """Return (last_message_id, role, single-line preview) for newest-first items."""
    if not items:
        return None, "?", ""
    newest = items[0]
    mid = get_message_id(newest)
    role = get_message_role(newest)
    text = message_text(newest) or ""
    preview = " ".join(text.split())[:PREVIEW_CHARS]
    return mid, role, preview


class WatcherCache:
    """Thread-safe in-memory view of tracked sessions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}
        self._order: list[str] = []
        self._seq = 0
        self._last_error: str | None = None

    # ------------------------------------------------------------ tracking ---

    def track(self, session_id: str | None) -> None:
        """Remember a session. Bounded; oldest entries are evicted past the limit."""
        if not isinstance(session_id, str) or not session_id:
            return
        with self._lock:
            if session_id in self._entries:
                return
            while len(self._entries) >= TRACK_LIMIT:
                oldest = self._order.pop(0)
                self._entries.pop(oldest, None)
            self._entries[session_id] = {
                "last_message_id": None,
                "role": "?",
                "state": "unknown",
                "preview": "",
                "items": [],
                "last_change_seq": 0,
                "updated_at": 0.0,
            }
            self._order.append(session_id)

    def tracked_ids(self) -> list[str]:
        with self._lock:
            return list(self._entries.keys())

    # -------------------------------------------------------------- polling ---

    def update(self, active_ids: set[str], fetch_messages) -> int:
        """One poll cycle. fetch_messages(sid) returns raw items (newest first).

        Fetch failures for one session never fail the cycle; that session
        simply keeps its old snapshot. Returns the number of changed sessions.
        """
        with self._lock:
            sids = list(self._entries.keys())
        changed = 0
        for sid in sids:
            try:
                items = fetch_messages(sid)
            except Exception as e:  # noqa: BLE001 — one bad session must not stop the cycle
                logger.debug("watcher fetch failed for %s: %s", sid, e)
                continue
            if not isinstance(items, list):
                continue
            items = [m for m in items if isinstance(m, dict)][:SNAPSHOT_MESSAGES]
            state = "running" if sid in active_ids else "idle"
            mid, role, preview = _summarize(items)
            now = time.time()
            with self._lock:
                entry = self._entries.get(sid)
                if entry is None:
                    continue
                if (
                    entry["last_message_id"] != mid
                    or entry["state"] != state
                    or entry["preview"] != preview
                ):
                    self._seq += 1
                    entry["last_message_id"] = mid
                    entry["role"] = role
                    entry["state"] = state
                    entry["preview"] = preview
                    entry["last_change_seq"] = self._seq
                    changed += 1
                entry["items"] = items
                entry["updated_at"] = now
        return changed

    def note_error(self, short: str) -> None:
        with self._lock:
            self._last_error = short

    def clear_error(self) -> None:
        with self._lock:
            self._last_error = None

    # ------------------------------------------------------------- snapshots ---

    def store_snapshot(self, session_id: str, items: list) -> None:
        """Refresh a session's cached message list without bumping the seq."""
        if not isinstance(session_id, str) or not session_id:
            return
        clean = [m for m in items if isinstance(m, dict)][:SNAPSHOT_MESSAGES]
        now = time.time()
        with self._lock:
            entry = self._entries.get(session_id)
            if entry is None:
                return
            # Refresh the visible snapshot; change detection runs on the
            # next poll cycle so seq numbers stay poll-consistent.
            entry["items"] = clean
            entry["updated_at"] = now

    def snapshot_for(self, session_id: str) -> tuple[list, float] | None:
        """Return (items copy, age seconds), or None when nothing cached."""
        now = time.time()
        with self._lock:
            entry = self._entries.get(session_id)
            if entry is None or not entry["items"]:
                return None
            return list(entry["items"]), now - entry["updated_at"]

    def snapshot_fresh(self, session_id: str, max_age_seconds: float) -> bool:
        snap = self.snapshot_for(session_id)
        return snap is not None and snap[1] <= max_age_seconds

    # --------------------------------------------------------------- pending ---

    def pending(self, since_token: str = "", last_seen: dict | None = None) -> str:
        """Format completions/new messages since the watermark. Memory only."""
        with self._lock:
            seq = self._seq
            entries = {sid: dict(e) for sid, e in self._entries.items()}
            err = self._last_error
        token_note = ""
        if isinstance(last_seen, dict) and last_seen:
            selected: list[str] = []
            for sid, entry in entries.items():
                mid = entry["last_message_id"]
                if mid is None:
                    continue
                if sid in last_seen:
                    if last_seen[sid] != mid:
                        selected.append(sid)
                else:
                    # Tracked but never confirmed seen by this caller.
                    selected.append(sid)
        else:
            filt = parse_token(since_token) if isinstance(since_token, str) else 0
            if isinstance(since_token, str) and since_token and filt == 0 and not since_token.startswith(TOKEN_PREFIX + "0"):
                token_note = "# note: unrecognized since_token; showing all tracked\n"
            selected = [
                sid
                for sid, entry in entries.items()
                if entry["last_message_id"] is not None and entry["last_change_seq"] > filt
            ]
        lines = ["# pending results", f"# next_token: {make_token(seq)}", f"# watcher: {err or 'ok'}"]
        if token_note:
            lines.append(token_note.rstrip("\n"))
        if not selected:
            lines.append("(nothing new)")
            return "\n".join(lines) + "\n"
        for sid in sorted(selected):
            entry = entries[sid]
            mid = entry["last_message_id"] or "?"
            lines.append(
                f"- [{sid}] {entry['state']}/{entry['role']} "
                f"last={mid}: {entry['preview']}"
            )
        return "\n".join(lines) + "\n"


_cache_singleton = WatcherCache()
_thread_lock = threading.Lock()
_thread: threading.Thread | None = None
_stop_event: threading.Event | None = None


def get_cache() -> WatcherCache:
    return _cache_singleton


def _watch_loop(cache: WatcherCache, poll_seconds: float, stop: threading.Event) -> None:
    from . import opencode_client as oc

    while True:
        try:
            payload = oc.api_get("/api/session/active")
            data = payload.get("data", {}) if isinstance(payload, dict) else {}
            active_ids = set(data.keys()) if isinstance(data, dict) else set()
            cache.update(
                active_ids,
                lambda sid: payload_items(
                    oc.api_get(
                        f"/api/session/{sid}/message",
                        params={"limit": str(SNAPSHOT_MESSAGES), "order": "desc"},
                    )
                ),
            )
            cache.clear_error()
        except Exception as e:  # noqa: BLE001 — the watcher must never take the server down
            cache.note_error(f"{type(e).__name__}")
            logger.debug("watcher cycle failed: %s", e)
        if stop.wait(poll_seconds):
            break


def start_watcher(cache: WatcherCache | None = None, poll_seconds: float | None = None) -> WatcherCache:
    """Start the daemon watcher thread (idempotent). Returns the cache in use."""
    global _thread, _stop_event
    with _thread_lock:
        if _thread is not None and _thread.is_alive():
            return cache or _cache_singleton
        active_cache = cache or _cache_singleton
        secs = poll_seconds if poll_seconds is not None else get_poll_seconds()
        stop = threading.Event()
        thread = threading.Thread(
            target=_watch_loop,
            args=(active_cache, secs, stop),
            name="opencode-bridge-watch",
            daemon=True,
        )
        _stop_event = stop
        _thread = thread
        thread.start()
        return active_cache


def stop_watcher() -> None:
    """Stop the watcher thread if running (used by tests / shutdown)."""
    global _thread, _stop_event
    with _thread_lock:
        thread, stop = _thread, _stop_event
        _thread, _stop_event = None, None
    if stop is not None:
        stop.set()
    if thread is not None:
        thread.join(timeout=5.0)
