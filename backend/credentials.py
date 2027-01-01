"""Per-request OpenRouter keys.

Visitors bring their own OpenRouter key. The browser sends it in the
``X-OpenRouter-Key`` header on the requests that need it, and the server keeps
it only in memory for the life of that request or background job:

* inside a job thread it lives in a ContextVar (``use_openrouter_key``), so two
  visitors' jobs running at the same time never see each other's key;
* a child process gets it through its own environment (``child_env``) as
  ``DALTP_OPENROUTER_KEY``, never on the command line;
* it is never written to the database, job metadata, manifests or logs, and
  ``redact`` scrubs key-shaped text from anything shown to users.

Inside the API server, the server's own ``OPENROUTER_API_KEY`` is used only when
``DALTP_SERVER_OPENROUTER_KEY_FALLBACK=1`` (handy for local development). Leave
it unset on a public deployment so visitors can never spend the owner's credit.
The command-line scripts, run on their own, still read ``OPENROUTER_API_KEY``.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import re
from collections.abc import Iterator

HEADER_NAME = "X-OpenRouter-Key"
CHILD_ENV_NAME = "DALTP_OPENROUTER_KEY"
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"

# OpenRouter keys look like sk-or-v1-<64 hex>. Accept the sk-or- family with a
# conservative character set so the header can't carry anything else.
_KEY_PATTERN = re.compile(r"^sk-or-[A-Za-z0-9_-]{16,200}$")
_KEY_LIKE = re.compile(r"sk-or-[A-Za-z0-9_-]{8,}")

_current_key: contextvars.ContextVar[str | None] = contextvars.ContextVar("daltp_openrouter_key", default=None)


class MissingOpenRouterKey(RuntimeError):
    """Raised when an AI step needs a visitor key and none was provided."""

    def __init__(self) -> None:
        super().__init__(
            "Add your OpenRouter key in DALTP (Settings, OpenRouter key) to run this step. "
            "DALTP uses your key for dataset generation, embeddings and base/RAG evaluation."
        )


def is_valid_key(value: str | None) -> bool:
    return bool(value) and bool(_KEY_PATTERN.match(value.strip()))


def normalize_key(value: str | None) -> str | None:
    """Return a cleaned key, or None when the header is missing or malformed."""
    if not value:
        return None
    cleaned = value.strip()
    return cleaned if is_valid_key(cleaned) else None


def server_fallback_enabled() -> bool:
    """Whether OPENROUTER_API_KEY from the environment may be used.

    Inside the API server (and the child processes it starts) only when
    DALTP_SERVER_OPENROUTER_KEY_FALLBACK=1. The command-line scripts, run
    outside the server, keep using OPENROUTER_API_KEY as before.
    """
    if os.getenv("DALTP_SERVER_OPENROUTER_KEY_FALLBACK", "").strip().lower() in {"1", "true", "yes"}:
        return True
    return not os.getenv("DALTP_API_SERVER")


def openrouter_key() -> str | None:
    """The key for the current request, job or child process, if any."""
    key = _current_key.get()
    if key:
        return key
    key = os.getenv(CHILD_ENV_NAME)
    if key:
        return key
    if server_fallback_enabled():
        return os.getenv("OPENROUTER_API_KEY") or None
    return None


def require_openrouter_key() -> str:
    key = openrouter_key()
    if not key:
        raise MissingOpenRouterKey()
    return key


@contextlib.contextmanager
def use_openrouter_key(key: str | None) -> Iterator[None]:
    token = _current_key.set(key or None)
    try:
        yield
    finally:
        _current_key.reset(token)


def child_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a child process: the current key under its own name.

    The server's own OPENROUTER_API_KEY is removed unless the fallback is on, so
    a child can't quietly use the owner's credit.
    """
    env = dict(os.environ if base is None else base)
    env.pop(CHILD_ENV_NAME, None)
    if not server_fallback_enabled():
        env.pop("OPENROUTER_API_KEY", None)
    key = openrouter_key()
    if key:
        env[CHILD_ENV_NAME] = key
    return env


def redact(text: str | None) -> str:
    """Remove the current key and anything key-shaped from text."""
    value = str(text or "")
    key = _current_key.get() or os.getenv(CHILD_ENV_NAME)
    if key:
        value = value.replace(key, "[redacted key]")
    return _KEY_LIKE.sub("[redacted key]", value)
