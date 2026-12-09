# Society Event Helper Agent

A build-your-own AI agent with a **think-act-observe loop** that helps students
register for the Northbridge University Robotics Society Annual Showcase 2027
and answers questions about the event.

## Assignment

This project implements the "Build Your Own AI Agent" assignment: a small AI
agent that solves one real, repetitive problem (event registration and FAQ
answering) using a custom think-act-observe loop, not a pre-built agent
framework.

## Problem solved

Students repeatedly ask the same questions about the Robotics Society showcase
(event date, venue, registration process) and need to register as attendees.
The agent handles FAQ questions, attendee registration, and reminder-draft
creation, with a human in the loop for any action that changes data.

## Features

- **LLM brain**: Google Gemini via LangChain (`ChatGoogleGenerativeAI`)
- **5 custom tools** (Python functions):
  - `read_event_faqs` — read the event FAQ document
  - `list_attendees` — list registered attendees
  - `register_attendee` — register a new attendee (state-changing, needs approval)
  - `draft_reminder_message` — draft a reminder email for an attendee
  - `save_draft_message` — save a draft to file (state-changing, needs approval)
- **Custom think-act-observe loop**: LLM picks a tool, code runs it, result goes
  back to the LLM, repeats until the task is done
- **Step limit**: maximum 10 steps so the agent can never run forever
- **Human approval**: required before any state-changing action
- **Step log**: every step is printed with thought, tool used, and observation

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Add your free Google AI Studio key to .env
python -m src.agent
```

## How to run

1. Get a free key from https://aistudio.google.com/apikey
2. Copy `.env.example` to `.env` and paste your key in `GOOGLE_API_KEY`
3. Run: `python -m src.agent`
4. Type a request such as:
   - "What time does the event start?"
   - "Register Uzair Khan as uzair@demo.edu for the morning session"
   - "Draft a reminder for Uzair Khan"

The agent will think, call tools, and show every step in the log. For
state-changing actions (registration, saving drafts), you will be asked to
approve before anything is executed.

## Example interaction

```
You: Register Uzair Khan as uzair@demo.edu for the morning session

[Step 1] Thought: The user wants to register...
  Tool: register_attendee
  Input: name=Uzair Khan, email=uzair@demo.edu, session=morning
HUMAN APPROVAL REQUIRED
Tool: register_attendee
Input: name=Uzair Khan, email=uzair@demo.edu, session=morning
Approve? (yes/no): yes
Tool 'register_attendee' returned:
Registered Uzair Khan (uzair@demo.edu) for morning at 2026-12-10 14:30:00.

AGENT STEP LOG
...
```

## Files

| File | Purpose |
|------|---------|
| `src/agent.py` | Agent with think-act-observe loop, step limit, human approval, step log |
| `src/tools.py` | 5 custom tools over synthetic event data |
| `data/event_faq.txt` | Event FAQ document |
| `data/attendees.csv` | Attendee registration store |
| `data/drafts/` | Saved reminder drafts |
| `.env.example` | API key template (never commit the real `.env`) |
| `requirements.txt` | Pinned dependencies |

## What went wrong (reflection)

During development, the LLM sometimes returned tool inputs in an unexpected
format (free text instead of `key=value` pairs), causing `TypeError` when
calling tools. I fixed this by adding a fallback that tries positional
arguments and by adding clear `INPUT:` formatting instructions in the system
prompt so the LLM knows exactly how to structure tool calls.

## Submission

- Code: This repository (`OwnAgent/` folder)
- Demo video: 2–3 minute recording of a full agent run with the step log
- Reflection: See "What went wrong" section above
