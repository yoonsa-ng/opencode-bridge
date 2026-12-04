"""Env-based configuration. Fail loudly on missing secrets; never log values."""

from __future__ import annotations

import os
from pathlib import Path


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


def _looks_like_root(p: Path) -> bool:
    """A repo root has the source tree or an opencode-bridge pyproject."""
    if (p / "src" / "opencode_bridge" / "__init__.py").exists():
        return True
    pp = p / "pyproject.toml"
    if pp.exists():
        try:
            text = pp.read_text(encoding="utf-8", errors="ignore")
            if "opencode-bridge" in text and "[project]" in text:
                return True
        except OSError:
            pass
    return False


def _repo_root() -> Path:
    """Find the project root.

    Anchors on the process working directory (the service wrapper cd's
    into the checkout first), falling back to a source-layout walk only if
    cwd doesn't look like the project, so an installed
    package never resolves data dirs into site-packages.
    """
    explicit = os.getenv("OPENCODE_BRIDGE_REPO_ROOT")
    if explicit:
        return Path(explicit)
    cwd = Path.cwd()
    for cand in (cwd, *cwd.parents):
        if _looks_like_root(cand):
            return cand
        if len(cand.parts) <= 2:  # don't walk all the way to /
            break
    here = Path(__file__).resolve()
    for cand in (here.parent, *here.parents):
        if _looks_like_root(cand):
            return cand
    return cwd


REPO_ROOT = _repo_root()


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ConfigError(f"Required env var {name} is not set.")
    return value


def get_auth_token(required: bool = False) -> str | None:
    """Return BRIDGE_AUTH_TOKEN, or None if unset.

    When required=True (HTTP mode), raise if missing — the server must not
    serve unauthenticated HTTP.
    """
    token = os.getenv("BRIDGE_AUTH_TOKEN")
    if required and not token:
        raise ConfigError("BRIDGE_AUTH_TOKEN env var must be set to serve HTTP.")
    return token


def get_opencode_base_url() -> str:
    """Return OPENCODE_BASE_URL without trailing slash. Fail loudly if missing."""
    raw = os.getenv("OPENCODE_BASE_URL")
    if not raw:
        raise ConfigError("OPENCODE_BASE_URL env var is not set.")
    return raw.rstrip("/")


def get_service_password() -> str:
    """Return OPENCODE_SERVICE_PASSWORD. Fail loudly if missing. Never log it."""
    password = os.getenv("OPENCODE_SERVICE_PASSWORD")
    if not password:
        raise ConfigError("OPENCODE_SERVICE_PASSWORD env var is not set.")
    return password
