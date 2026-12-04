"""Normalise model output that arrives as text blocks instead of a string."""

from __future__ import annotations


def to_text(value) -> str:
    """Return readable text from str, dict, or nested lists of content blocks.

    Recent Gemini models may return ``AIMessage.content`` as a list of blocks
    such as ``[{"type": "text", "text": "...", "extras": {...}}]``. Signatures
    and other metadata are discarded; only text is kept.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("text", "content", "value"):
            if key in value:
                return to_text(value[key])
        return ""
    if isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            part = to_text(item)
            if part:
                parts.append(part)
        return "\n\n".join(parts)
    return str(value).strip()
