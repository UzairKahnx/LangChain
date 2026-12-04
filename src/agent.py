"""LangGraph agent with deterministic tools and per-thread conversation memory."""

from __future__ import annotations

from functools import lru_cache

from langgraph.checkpoint.memory import MemorySaver

from .config import api_key, clear_model_cache, get_model
from .prompts import AGENT_SYSTEM_PROMPT
from .text import to_text
from .tools import TOOLS

try:  # LangChain 1.x / current API
    from langchain.agents import create_agent

    _MODERN_API = True
except ImportError:  # Older LangGraph-only installations
    from langgraph.prebuilt import create_react_agent

    _MODERN_API = False


@lru_cache(maxsize=None)
def get_agent(key: str | None = None):
    """Create (once per key) a tool-using agent with an in-memory checkpointer."""
    key = key or api_key()
    model = get_model(0.3, key)
    memory = MemorySaver()

    if _MODERN_API:
        return create_agent(
            model=model,
            tools=TOOLS,
            system_prompt=AGENT_SYSTEM_PROMPT,
            checkpointer=memory,
        )

    try:
        return create_react_agent(
            model=model,
            tools=TOOLS,
            prompt=AGENT_SYSTEM_PROMPT,
            checkpointer=memory,
        )
    except TypeError:
        return create_react_agent(
            model=model,
            tools=TOOLS,
            state_modifier=AGENT_SYSTEM_PROMPT,
            checkpointer=memory,
        )


def last_agent_text(result: dict) -> str:
    """Return the agent's final answer as clean text, not raw content blocks."""
    return to_text(result["messages"][-1].content)


def used_tools(result: dict) -> list[str]:
    """List the tool names the agent called during the latest invocation."""
    names = []
    for message in result.get("messages", []):
        for call in getattr(message, "tool_calls", None) or []:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
            if name:
                names.append(name)
    return names


def clear_agent_cache() -> None:
    """Forget the cached agent when the API key or model is changed."""
    get_agent.cache_clear()
    clear_model_cache()
