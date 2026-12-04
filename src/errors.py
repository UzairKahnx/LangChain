"""Turn Gemini provider errors into short, actionable setup messages."""

from __future__ import annotations


def friendly_error(error: Exception) -> str:
    """Explain the common authentication/access failures students will see."""
    text = str(error)
    upper = text.upper()

    if "403" in text or "PERMISSION_DENIED" in upper or "ACCESS_DENIED" in upper:
        return (
            "Permission denied (403): this key's project cannot use the Generative "
            "Language API. Enable 'Generative Language API' for that project in the "
            "Google Cloud console, or create a new key from AI Studio inside the "
            "project where the API is enabled. Also check the key's API restrictions. "
            "If all of that is correct and it still fails, the account/project needs "
            "Google's manual review (known 403 ACCESS_DENIED issue)."
        )
    if "401" in text or "UNAUTHENTICATED" in upper:
        return (
            "Authentication failed (401): the key is invalid, was pasted twice, was "
            "renamed, or belongs to a different project. Paste a fresh full AQ. or "
            "AIza key on the first screen."
        )
    if "404" in text or "NOT_FOUND" in upper:
        return (
            "Model not found: set GEMINI_MODEL=gemini-3.5-flash-lite in your local "
            ".env file. Other current options are gemini-3.8-flash and gemini-4-hydrogen. "
            "Deprecated 2.5 names are auto-upgraded by the app."
        )
    if "429" in text or "RESOURCE_EXHAUSTED" in upper:
        return "Rate limit reached (429): wait a minute and try again."
    return text
