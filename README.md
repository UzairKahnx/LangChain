# LangChain — University Student Support Desk

CampusAssist is a Streamlit application that triages university support tickets,
routes them to a specialist prompt, and answers record questions through a
tool-using LangGraph agent with conversation memory.

## Live deployment

**https://langchain-d46n4ukrqkflgkjsmbzv9a.streamlit.app/**

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Enter your free Gemini key in the sidebar → 🔑 API key and click **Apply key**.
