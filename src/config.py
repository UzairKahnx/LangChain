"""Environment configuration and lazy model construction.

The model is created only when it is first needed, so schemas, prompts and
synthetic-data tools can be imported and tested without an API key.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "gemini-2.5-flash"


def is_valid_key(key: str | None) -> bool:
    """Ignore empty values and untouched placeholders from .env.example."""
    if not key:
        return False
    value = key.strip().lower()
    return not (
        value.startswith("your_")
        or "your_key" in value
        or value.startswith("<")
    )


def api_key() -> str | None:
    """Return the current user's key (Streamlit session first, then .env)."""
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is not None:
            session_key = st.session_state.get("api_key")
            if is_valid_key(session_key):
                return session_key.strip()
    except Exception:
        # Not running inside Streamlit (tests and scripts) - fall back to env.
        pass
    env_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    return env_key.strip() if is_valid_key(env_key) else None


def has_api_key() -> bool:
    return bool(api_key())


def set_api_key(key: str) -> None:
    """Set a key for the current process only (used by the Streamlit sidebar)."""
    os.environ["GOOGLE_API_KEY"] = key.strip()


def model_name() -> str:
    return os.getenv("GEMINI_MODEL") or DEFAULT_MODEL


def clear_model_cache() -> None:
    """Forget cached models after a key or model change."""
    get_model.cache_clear()


@lru_cache(maxsize=None)
def get_model(temperature: float = 0.3, key: str | None = None):
    """Build a ChatGoogleGenerativeAI instance (or raise a clear setup error).

    Cached per key so one user's key can never be reused by another session.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    key = key or api_key()
    if not key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and paste a free "
            "key from https://aistudio.google.com/apikey, or enter it in the "
            "Streamlit sidebar."
        )

    return ChatGoogleGenerativeAI(
        model=model_name(),
        temperature=temperature,
        google_api_key=key,
    )
