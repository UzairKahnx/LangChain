# CampusAssist — LangChain University Student Support Desk

![Streamlit dashboard](screenshots/streamlit_app.png)

A Streamlit application that triages university support tickets, routes them to a
specialist prompt, and answers record questions through a tool-using LangGraph
agent with conversation memory. Built by customising the class notebook's
e-commerce support system for an **academic support** niche.

## Problem

Students repeatedly ask the same fee, admission, registration, exam, hostel and
scholarship questions. Staff time is spent sorting messages before answering
them. CampusAssist sorts the ticket, retrieves the relevant handbook policy,
produces a first-line answer, and escalates matters that need a human office.
All records are **synthetic** — this is a demonstration, not a live university
system.

## Features

- **Structured triage** — Pydantic output with category, sentiment, urgency
  (1–5), one-line summary, suggested team and human-review flag.
- **Customised prompts** — triage instructions plus six domain-specific
  handler prompts, each with university rules and escalation limits.
- **Conditional routing** — `RunnableBranch` sends each ticket to the matching
  handler, with an "Other" fallback.
- **Parallel processing** — `RunnableParallel` + `RunnableLambda` run analysis
  and deterministic policy lookup together; `.batch()` processes many tickets.
- **Tool-using agent** — eight `@tool` functions over synthetic JSON data,
  orchestrated by a LangGraph agent with `MemorySaver` and per-thread history.
- **Streamlit dashboard** — Triage, Agent Chat, Batch Test and Architecture tabs.
- **Safe by design** — API keys stay in environment variables; no real student
  data, no password or card-number requests, informational-only disclaimers.

## Concepts used (mapping to the class notebook)

| Notebook concept | Implementation |
| --- | --- |
| Chat model and messages | `src/config.py` — Gemini via `ChatGoogleGenerativeAI` |
| `ChatPromptTemplate` / LCEL | `src/prompts.py`, `src/chains.py` |
| `StrOutputParser` | `src/chains.py` (`category_chain`, handler chains) |
| `invoke()` / `batch()` | `explain()`, `batch_analyze()`, Batch Test tab |
| Pydantic + `with_structured_output()` | `src/schemas.py`, `triage_chain()` |
| `RunnableParallel` / `RunnableLambda` | `explain_chain()` and policy-note lookup |
| `RunnableBranch` | `routing_branch()` |
| `@tool` | `src/tools.py` and `src/data/*.json` |
| LangGraph agent + `MemorySaver` + `thread_id` | `src/agent.py`, Agent Chat tab |
| Gradio UI | Replaced by `app.py` (Streamlit) |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## 🚀 Live deployment

CampusAssist is deployed on Streamlit Cloud:

**https://langchain-d46n4ukrqkflgkjsmbzv9a.streamlit.app/**

Open the link, paste your free Gemini key (`AQ.` or `AIza`) in the sidebar,
click **Apply key**, and start triaging university support tickets.

## Local setup

The dashboard opens immediately at `http://localhost:8501`. Enter your free
Gemini key in the **sidebar → 🔑 API key** and click **Apply key**. The key is
held only in that browser session; cached chains are isolated per key so users
never share a model. You can also configure it the Streamlit way:

- local `.env`: copy `.env.example` to `.env` and set `GOOGLE_API_KEY=...`
- deployed app: add `GOOGLE_API_KEY` to `.streamlit/secrets.toml` (git-ignored)

The sidebar shows which source is active and can remove a session key. To use an
another model, put `GEMINI_MODEL=gemini-3.8-flash` or `gemini-4-hydrogen` in `.env`. Deprecated 2.5 names are auto-upgraded to `gemini-3.5-flash-lite`. Both new `AQ.`
authorization keys and older `AIza` keys are accepted; a duplicated paste is
repaired automatically.

## Testing

```powershell
python tests/test_inputs.py --offline   # no key needed: schemas, prompts, tools
python tests/test_inputs.py --online    # 16 tickets through the real .batch() chain
python tests/test_inputs.py --agent     # also run one live tool-calling agent turn
```

The online run prints a category-agreement table against expected labels. The
Batch Test tab shows the same structured results inside the app.

## Example interactions

- *"My card was charged twice for the semester fee"* → Fees & Payments,
  Negative, urgency 4, Bursar's Office; routed answer explains the 14-day
  refund rule and how to verify the charge.
- *"Where is the CS-201 exam?"* → Exams & Results; the agent can call
  `get_exam_timetable` for `CS-201` and quote the synthetic venue.
- *"What is my STU-1002 balance?"* → the agent calls `get_fee_status` instead of
  guessing, and ends with the informational-only disclaimer.

## Troubleshooting

- **401 / `ACCESS_TOKEN_TYPE_UNSUPPORTED`** — the key is invalid, pasted twice, or from another project. Paste a fresh full `AQ.` or `AIza` key.
- **403 / `PERMISSION_DENIED`** — enable **Generative Language API** for that key's Google Cloud project, or create the key from AI Studio inside the project where the API is enabled. Check key restrictions. If the API is already enabled and calls still fail while the AI Studio playground works, this is a known account/project-level restriction — request a manual review from Google at https://discuss.ai.google.dev/c/gemini-api/.
- **404 / model not found** — `gemini-2.5-flash` is deprecated for new projects. Use `GEMINI_MODEL=gemini-3.5-flash-lite` (default) or `gemini-3.8-flash`.

The app converts these provider errors into the same actionable messages.

## Repository hygiene

`.env`, `.venv/`, caches, course reference files and the `submission/` folder
are git-ignored. The LMS package under `submission/` is built separately and is
not part of this repository.

**GitHub:** https://github.com/UzairKahnx/LangChain
