"""Environment configuration and lazy model construction.

The model is created only when it is first needed, so schemas, prompts and
synthetic-data tools can be imported and tested without an API key.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Old names in an existing .env must not break the app: 2.5 Flash is deprecated
# and new projects receive 404 for it. Route those names to current models.
DEPRECATED_MODELS = {
    "gemini-2.5-flash": "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite": "gemini-3.5-flash-lite",
    "gemini-2.0-flash": "gemini-3.5-flash-lite",
    "gemini-2.0-flash-lite": "gemini-3.5-flash-lite",
}


def normalize_key(raw: str | None) -> str | None:
    """Clean a pasted key and repair an accidentally duplicated copy.

    Google AI Studio now issues authorization keys beginning with ``AQ.``
    (older ones begin with ``AIza``). Both work in ``x-goog-api-key``. A common
    copy-paste mistake is pasting the same key twice; the second marker is a
    reliable place to cut.
    """
    if not raw:
        return None
    key = raw.strip()
    for marker in ("AQ.", "AIza"):
        first = key.find(marker)
        if first == -1:
            continue
        second = key.find(marker, first + len(marker))
        if second != -1:
            key = key[:second].strip()
    return key or None


def is_valid_key(raw: str | None) -> bool:
    """Accept AQ. / AIza keys; ignore empty values and .env placeholders."""
    key = normalize_key(raw)
    if not key:
        return False
    lowered = key.lower()
    if lowered.startswith("your_") or "your_key" in lowered or lowered.startswith("<"):
        return False
    return key.startswith("AQ.") or key.startswith("AIza")


def _session_key() -> str | None:
    """Key entered in the current Streamlit browser session."""
    try:
        import streamlit as st
        from streamlit.runtime import Runtime

        if Runtime.exists():
            return st.session_state.get("api_key")
    except Exception:
        pass
    return None


def _secrets_key() -> str | None:
    """Key from .streamlit/secrets.toml, if configured."""
    try:
        import streamlit as st
        from streamlit.runtime import Runtime

        if Runtime.exists():
            return st.secrets.get("GOOGLE_API_KEY") or st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass
    return None


def key_source() -> str | None:
    """Where the active key came from: session, secrets, env, or nothing."""
    if is_valid_key(_session_key()):
        return "session"
    if is_valid_key(_secrets_key()):
        return "secrets"
    env_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if is_valid_key(env_key):
        return "env"
    return None


def api_key() -> str | None:
    """Return the active key: session, then Streamlit secrets, then .env."""
    for candidate in (_session_key(), _secrets_key()):
        if is_valid_key(candidate):
            return normalize_key(candidate)
    env_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    return normalize_key(env_key) if is_valid_key(env_key) else None


def has_api_key() -> bool:
    return bool(api_key())


def set_api_key(key: str) -> None:
    """Set a normalised key for the current process only."""
    os.environ["GOOGLE_API_KEY"] = normalize_key(key) or ""


def model_name() -> str:
    configured = (os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    return DEPRECATED_MODELS.get(configured, configured)


def clear_model_cache() -> None:
    """Forget cached models after a key or model change."""
    get_model.cache_clear()


@lru_cache(maxsize=None)
def get_model(temperature: float = 0.3, key: str | None = None):
    """Build a ChatGoogleGenerativeAI instance (or raise a clear setup error).

    Cached per key so one user's key can never be reused by another session.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    key = normalize_key(key) or api_key()
    if not key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and paste a free "
            "key from https://aistudio.google.com/apikey (AQ. or AIza format), or "
            "enter it on the first Streamlit screen."
        )

    # Current Gemini models use fixed sampling defaults; passing temperature
    # only produces a warning and is ignored by the API.
    return ChatGoogleGenerativeAI(model=model_name(), google_api_key=key)
