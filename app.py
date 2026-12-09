"""Streamlit dashboard for CampusAssist, the university student support desk.

Run with:  streamlit run app.py

The key is configured in the sidebar (or via .env / .streamlit/secrets.toml).
The dashboard is always available; only model calls need a key.
"""

from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st

from src.agent import clear_agent_cache, get_agent, last_agent_text, used_tools
from src.chains import batch_analyze, clear_chain_cache, explain
from src.config import (
    api_key,
    clear_model_cache,
    is_valid_key,
    key_source,
    model_name,
    normalize_key,
)
from src.errors import friendly_error

st.set_page_config(
    page_title="CampusAssist - University Support Desk",
    page_icon="🎓",
    layout="wide",
)

if "api_key" not in st.session_state:
    st.session_state.api_key = None
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"campus-{uuid.uuid4().hex[:8]}"
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None


def reset_caches() -> None:
    """Forget model/chains/agent built with a previous key."""
    clear_model_cache()
    clear_chain_cache()
    clear_agent_cache()


key = api_key()
source = key_source()

SOURCE_LABELS = {
    "session": "this session (sidebar)",
    "secrets": "Streamlit secrets",
    "env": "local .env file",
}

with st.sidebar:
    st.title("🎓 CampusAssist")
    st.caption("Northbridge University student support desk (demo)")
    st.divider()

    st.subheader("🔑 API key")
    st.caption("Use your own free Gemini key (`AQ.` or `AIza`). It is kept in this browser session only.")
    typed_key = st.text_input(
        "Gemini API key",
        type="password",
        key="sidebar_key_input",
        placeholder="AQ.... or AIza...",
    )
    if st.button("Apply key", use_container_width=True):
        candidate = normalize_key(typed_key)
        if is_valid_key(candidate):
            st.session_state.api_key = candidate
            if candidate != (typed_key or "").strip():
                st.toast("Removed an accidentally duplicated copy of the key.")
            reset_caches()
            st.rerun()
        else:
            st.warning("Enter a valid key starting with AQ. or AIza.")

    if source:
        st.success(f"Active key: {SOURCE_LABELS.get(source, source)}")
    else:
        st.info("No key set. Paste one above to run the chains.")
    if source == "session":
        if st.button("Remove session key", use_container_width=True):
            st.session_state.api_key = None
            st.session_state.chat_messages = []
            st.session_state.last_result = None
            reset_caches()
            st.rerun()

    st.divider()
    st.subheader("Settings")
    st.write(f"Model: `{model_name()}`")
    st.write(f"Chat thread: `{st.session_state.thread_id}`")
    if st.button("Reset conversation", use_container_width=True):
        st.session_state.chat_messages = []
        st.session_state.thread_id = f"campus-{uuid.uuid4().hex[:8]}"
        st.session_state.last_result = None
        st.success("Conversation and thread reset.")
        st.rerun()
    st.divider()
    st.caption("Keys are never written to the repository.")


def require_key() -> bool:
    if not key:
        st.warning("Add your Gemini key in the sidebar under **API key** to run this.", icon="🔑")
        return False
    return True


st.title("CampusAssist — University Student Support Desk")
st.write(
    "Triage a student ticket, route it to the right university office, then ask "
    "the tool-using agent about synthetic student records."
)

SAMPLE_TICKETS = [
    "My card was charged twice for the semester fee. Please reverse it.",
    "Where can I find the CS-201 exam timetable and venue?",
    "CS-201 is full. Can I join the waitlist?",
    "Water is leaking in room B-204 and nobody has come to fix it.",
    "Has my Merit Grant been disbursed yet?",
    "What time does the university library open on Sundays?",
]

triage_tab, chat_tab, batch_tab, about_tab = st.tabs(
    ["🎫 Ticket Triage", "💬 Agent Chat", "🧪 Batch Test", "ℹ️ How it works"]
)

with triage_tab:
    st.subheader("Analyse and route one ticket")
    ticket = st.text_area(
        "Student message",
        height=120,
        placeholder="e.g. My fee payment failed but the portal shows a late penalty.",
    )
    if st.button("Analyse & route", type="primary"):
        if not ticket.strip():
            st.warning("Please type a student message first.")
        elif require_key():
            st.session_state.last_result = None
            with st.spinner("Triaging, retrieving policy note and routing..."):
                try:
                    st.session_state.last_result = explain(ticket.strip(), key=key)
                except Exception as error:
                    st.error(f"Could not process the ticket: {friendly_error(error)}")

    result = st.session_state.last_result
    if result:
        analysis = result["analysis"]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Category", analysis.category)
        col2.metric("Sentiment", analysis.sentiment)
        col3.metric("Urgency", f"{analysis.urgency}/5")
        col4.metric("Human review", "Yes" if analysis.needs_human_review else "No")

        st.markdown(f"**Suggested team:** {analysis.suggested_team}")
        st.markdown(f"**Summary:** {analysis.summary}")
        with st.expander("Policy note retrieved by RunnableLambda"):
            st.caption(result["policy_note"])
        st.subheader("Routed specialist response")
        st.markdown(result["routed_response"])

with chat_tab:
    st.subheader("Multi-turn agent with tools and memory")
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    prompt = st.chat_input("Ask about fees, courses, exams, hostel or scholarships...")
    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        if require_key():
            with st.spinner("CampusAssist is working..."):
                try:
                    response = get_agent(key=key).invoke(
                        {"messages": [("user", prompt)]},
                        config={"configurable": {"thread_id": st.session_state.thread_id}},
                    )
                    reply = last_agent_text(response)
                    tools = used_tools(response)
                    st.session_state.chat_messages.append({"role": "assistant", "content": reply})
                    with st.chat_message("assistant"):
                        st.write(reply)
                        if tools:
                            st.caption("Tools used: " + ", ".join(dict.fromkeys(tools)))
                except Exception as error:
                    st.error(f"Agent error: {friendly_error(error)}")

with batch_tab:
    st.subheader("Batch test with .batch()")
    st.write("Run the structured analysis chain over several inputs in parallel.")
    selected = st.multiselect(
        "Sample tickets",
        options=SAMPLE_TICKETS,
        default=SAMPLE_TICKETS[:4],
    )
    if st.button("Run batch test", type="primary"):
        if not selected:
            st.warning("Select at least one ticket.")
        elif require_key():
            with st.spinner("Analysing tickets in parallel..."):
                try:
                    analyses = batch_analyze(selected, key=key)
                except Exception as error:
                    st.error(f"Batch run failed: {friendly_error(error)}")
                else:
                    rows = [
                        {
                            "Student message": text,
                            "Category": analysis.category,
                            "Sentiment": analysis.sentiment,
                            "Urgency": analysis.urgency,
                            "Suggested team": analysis.suggested_team,
                        }
                        for text, analysis in zip(selected, analyses)
                    ]
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)
                    st.caption(f"Processed {len(rows)} tickets with LCEL .batch().")

with about_tab:
    st.subheader("How this maps to the class notebook")
    st.markdown(
        """
        | Class concept | Where it is used here |
        | --- | --- |
        | Chat model + messages | `src/config.py` (Gemini via LangChain) |
        | Customised prompt templates | `src/prompts.py` (triage + six domain handlers) |
        | LCEL prompt → model → parser | `src/chains.py` category and analysis chains |
        | `.batch()` | Batch Test tab |
        | Pydantic + `with_structured_output()` | `src/schemas.py` and `triage_chain()` |
        | `RunnableParallel` / `RunnableLambda` | Parallel triage and policy-note lookup |
        | `RunnableBranch` | Routing to a category-specific handler |
        | `@tool` | `src/tools.py` over synthetic JSON records |
        | LangGraph agent + `MemorySaver` | `src/agent.py`, one thread per chat session |
        | Gradio dashboard | Replaced by this Streamlit app |

        All records are synthetic. The assistant gives informational answers only
        and always recommends confirming with the Registrar or Bursar's Office.
        """
    )
