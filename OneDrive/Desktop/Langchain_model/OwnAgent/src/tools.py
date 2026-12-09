"""Custom tools for the Society Event Helper agent.

Each tool is an ordinary Python function. Tools that change state
(register_attendee, save_draft_message) require human approval before use.
"""

from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EVENT_FAQ_PATH = DATA_DIR / "event_faq.txt"
ATTENDEES_CSV = DATA_DIR / "attendees.csv"
DRAFTS_DIR = DATA_DIR / "drafts"


def ensure_dirs() -> None:
    """Make sure required directories exist."""
    DRAFTS_DIR.mkdir(parents=True, exist_ok=True)


def read_event_faqs() -> str:
    """Read the event FAQ document and return its contents."""
    ensure_dirs()
    if not EVENT_FAQ_PATH.exists():
        return "Event FAQ document not found."
    return EVENT_FAQ_PATH.read_text(encoding="utf-8")


def list_attendees() -> str:
    """List all currently registered attendees."""
    ensure_dirs()
    if not ATTENDEES_CSV.exists() or ATTENDEES_CSV.stat().st_size == 0:
        return "No attendees registered yet."
    with ATTENDEES_CSV.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        return "No attendees registered yet."
    lines = ["Registered attendees:"]
    for row in rows:
        lines.append(f"  - {row['name']} ({row['email']}) - {row['session']}")
    return "\n".join(lines)


def register_attendee(name: str, email: str, session: str) -> str:
    """Register a new attendee in the attendees CSV.

    This CHANGES data, so it requires human approval before execution.
    """
    ensure_dirs()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    file_exists = ATTENDEES_CSV.exists() and ATTENDEES_CSV.stat().st_size > 0
    with ATTENDEES_CSV.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if not file_exists:
            writer.writerow(["name", "email", "session", "registered_at"])
        writer.writerow([name, email, session, timestamp])

    return f"Registered {name} ({email}) for {session} at {timestamp}."


def draft_reminder_message(attendee_name: str, event_name: str) -> str:
    """Draft a reminder message for an attendee.

    Returns the drafted message text. Sending it would require a separate
    human-approved step; this tool only prepares the draft.
    """
    ensure_dirs()
    message = f"""Subject: Reminder - {event_name}

Dear {attendee_name},

This is a friendly reminder about {event_name}.

Date: 15 March 2027
Time: 10:00 AM - 4:00 PM
Venue: Engineering Building, Main Hall, Northbridge University

Please arrive by 9:30 AM for check-in. We look forward to seeing you!

Best regards,
Robotics Society Team
"""
    draft_path = DRAFTS_DIR / f"reminder_{attendee_name.replace(' ', '_')}.txt"
    draft_path.write_text(message, encoding="utf-8")
    return f"Draft reminder saved to {draft_path}\n\n---\n{message}"


def save_draft_message(filename: str, content: str) -> str:
    """Save a draft message to a file.

    This writes to disk, so it requires human approval before execution.
    """
    ensure_dirs()
    draft_path = DRAFTS_DIR / filename
    draft_path.write_text(content, encoding="utf-8")
    return f"Draft saved to {draft_path}"


TOOLS = {
    "read_event_faqs": read_event_faqs,
    "list_attendees": list_attendees,
    "register_attendee": register_attendee,
    "draft_reminder_message": draft_reminder_message,
    "save_draft_message": save_draft_message,
}

STATE_CHANGING_TOOLS = {"register_attendee", "save_draft_message"}
