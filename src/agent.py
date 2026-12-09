"""LangGraph agent with deterministic tools and per-thread conversation memory."""

from __future__ import annotations

from functools import lru_cache

from .config import api_key, clear_model_cache, get_model
from .prompts import AGENT_SYSTEM_PROMPT
from .text import to_text
from .tools import TOOLS


def _create_agent(model, tools, system_prompt, memory):
    """Create a tool-using agent, falling back across LangChain versions."""
    # Modern LangChain API (langchain >= 1.x)
    try:
        from langchain.agents import create_agent

        return create_agent(
            model=model,
            tools=tools,
            system_prompt=system_prompt,
            checkpointer=memory,
        )
    except Exception:
        pass

    # LangGraph prebuilt ReAct agent
    try:
        from langgraph.prebuilt import create_react_agent

        try:
            return create_react_agent(
                model=model,
                tools=tools,
                prompt=system_prompt,
                checkpointer=memory,
            )
        except TypeError:
            return create_react_agent(
                model=model,
                tools=tools,
                state_modifier=system_prompt,
                checkpointer=memory,
            )
    except Exception:
        pass

    raise RuntimeError(
        "Could not create a LangChain/LangGraph agent. Install langchain and "
        "langgraph-checkpoint and try again."
    )


@lru_cache(maxsize=None)
def get_agent(key: str | None = None):
    """Create (once per key) a tool-using agent with an in-memory checkpointer."""
    key = key or api_key()
    model = get_model(0.3, key)
    from langgraph.checkpoint.memory import MemorySaver

    memory = MemorySaver()
    return _create_agent(model, TOOLS, AGENT_SYSTEM_PROMPT, memory)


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
