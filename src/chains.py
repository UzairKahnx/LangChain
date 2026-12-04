"""LCEL chains: classification, structured analysis, parallel work and routing.

Every factory accepts an optional API key so cached chains stay isolated per
Streamlit user session.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

from .config import api_key, clear_model_cache, get_model
from .prompts import CATEGORY_HANDLERS, DEFAULT_HANDLER_KEY, TRIAGE_PROMPT
from .schemas import CATEGORIES, TicketAnalysis
from .text import to_text
from .tools import policy_hint

CATEGORY_ONLY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You classify university support messages. Reply with ONLY one of: "
            + ", ".join(CATEGORIES)
            + ". No explanation.",
        ),
        ("human", "{ticket_content}"),
    ]
)


@lru_cache(maxsize=None)
def category_chain(key: str | None = None):
    """Simple prompt -> model -> parser chain from the class notebook."""
    key = key or api_key()
    return CATEGORY_ONLY_PROMPT | get_model(0.0, key) | StrOutputParser()


@lru_cache(maxsize=None)
def triage_chain(key: str | None = None):
    """Structured analysis chain using Pydantic and with_structured_output."""
    key = key or api_key()
    return TRIAGE_PROMPT | get_model(0.0, key).with_structured_output(TicketAnalysis)


@lru_cache(maxsize=None)
def handler_chain(category: str, key: str | None = None):
    """Category-specific response chain with its own customised prompt."""
    key = key or api_key()
    prompt = CATEGORY_HANDLERS.get(category, CATEGORY_HANDLERS[DEFAULT_HANDLER_KEY])
    return prompt | get_model(0.3, key) | StrOutputParser()


@lru_cache(maxsize=None)
def routing_branch(key: str | None = None):
    """Send each ticket to the matching handler, with an 'Other' fallback."""
    key = key or api_key()
    branches = []
    for category in CATEGORIES:
        if category == DEFAULT_HANDLER_KEY:
            continue
        branches.append(
            (
                lambda state, chosen=category: state["category"] == chosen,
                RunnableLambda(
                    lambda state, chosen=category: handler_chain(chosen, key).invoke(state)
                ),
            )
        )
    fallback = RunnableLambda(
        lambda state: handler_chain(DEFAULT_HANDLER_KEY, key).invoke(state)
    )
    return RunnableBranch(*branches, fallback)


@lru_cache(maxsize=None)
def explain_chain(key: str | None = None):
    """Full pipeline: parallel triage + policy note, then conditional routing."""
    key = key or api_key()
    prepared = RunnableParallel(
        analysis=triage_chain(key),
        ticket_content=RunnablePassthrough(),
        policy_note=RunnableLambda(policy_hint),
    )

    def attach_routed_response(state: dict) -> dict:
        response = routing_branch(key).invoke(
            {
                "category": state["analysis"].category,
                "ticket_content": state["ticket_content"],
                "summary": state["analysis"].summary,
                "urgency": state["analysis"].urgency,
                "policy_note": state["policy_note"],
            }
        )
        return {**state, "routed_response": to_text(response)}

    return prepared | RunnableLambda(attach_routed_response)


def explain(ticket: str, key: str | None = None) -> dict:
    """Return analysis, policy note and routed answer for one ticket."""
    return explain_chain(key).invoke(ticket)


def batch_analyze(tickets: list[str], key: str | None = None) -> list[TicketAnalysis]:
    """Run the structured analysis chain over many inputs in parallel."""
    return triage_chain(key).batch(tickets, config={"max_concurrency": 4})


def clear_chain_cache() -> None:
    """Forget cached chains when the API key or model is changed."""
    category_chain.cache_clear()
    triage_chain.cache_clear()
    handler_chain.cache_clear()
    routing_branch.cache_clear()
    explain_chain.cache_clear()
    clear_model_cache()
