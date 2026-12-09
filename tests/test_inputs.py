"""Offline and online checks for CampusAssist.

Offline mode needs no API key and validates schemas, prompts, routing data and
tools. Online mode runs the real chains over every sample ticket with .batch().
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import ValidationError

from src.config import DEPRECATED_MODELS, api_key, has_api_key, is_valid_key, normalize_key
from src.errors import friendly_error
from src.text import to_text
from src.prompts import CATEGORY_HANDLERS, TRIAGE_PROMPT
from src.schemas import CATEGORIES, TicketAnalysis
from src.tools import (
    calculate_late_fee,
    find_student,
    get_course_schedule,
    get_fee_status,
    get_hostel_details,
    get_university_policy,
    policy_hint,
)

SAMPLE_TICKETS = [
    {"text": "My card was charged twice for the semester fee. Please reverse it.", "expected_category": "Fees & Payments"},
    {"text": "Where can I find the CS-201 exam timetable and venue?", "expected_category": "Exams & Results"},
    {"text": "I uploaded all documents last week. Any update on my admission offer?", "expected_category": "Admissions"},
    {"text": "CS-201 is full. Can I join the waitlist?", "expected_category": "Course Registration"},
    {"text": "Water is leaking in room B-204 and nobody has come to fix it.", "expected_category": "Hostel & Facilities"},
    {"text": "Has my Merit Grant been disbursed yet?", "expected_category": "Scholarships"},
    {"text": "What time does the university library open on Sundays?", "expected_category": "Other"},
    {"text": "The fee payment failed but the portal now shows a late penalty.", "expected_category": "Fees & Payments"},
    {"text": "When will the semester results be released?", "expected_category": "Exams & Results"},
    {"text": "I want to withdraw from the programme and get a refund.", "expected_category": "Fees & Payments"},
    {"text": "I need a prerequisite waiver for DA-310, can you approve it?", "expected_category": "Course Registration"},
    {"text": "My scholarship documents were rejected. What should I submit?", "expected_category": "Scholarships"},
    {"text": "My hostel room is too noisy, I want a room change.", "expected_category": "Hostel & Facilities"},
    {"text": "What is the transcript submission deadline for admission?", "expected_category": "Admissions"},
    {"text": "Is the campus gym open on Sunday?", "expected_category": "Other"},
    {"text": "Student STU-1002 still shows a 950 balance. How do I clear it?", "expected_category": "Fees & Payments"},
]


def run_offline() -> bool:
    """Validate everything that does not need an API key."""
    checks: list[tuple[str, bool]] = []

    valid = TicketAnalysis.model_validate(
        {
            "category": "Fees & Payments",
            "sentiment": "Negative",
            "urgency": 4,
            "summary": "Student was charged twice for a fee.",
            "suggested_team": "Bursar's Office",
            "needs_human_review": True,
        }
    )
    checks.append(("Pydantic schema accepts a valid analysis", valid.category == "Fees & Payments"))

    try:
        TicketAnalysis.model_validate(
            {
                "category": "Not A Category",
                "sentiment": "Negative",
                "urgency": 4,
                "summary": "Invalid category.",
                "suggested_team": "Registrar",
                "needs_human_review": False,
            }
        )
        rejected = False
    except ValidationError:
        rejected = True
    checks.append(("Pydantic schema rejects an invalid category", rejected))

    rendered = TRIAGE_PROMPT.format_messages(
        ticket_content="My fee payment failed", context="None"
    )
    checks.append(
        (
            "Triage prompt renders the ticket",
            any("My fee payment failed" in str(m.content) for m in rendered),
        )
    )

    handlers_ok = True
    for category, prompt in CATEGORY_HANDLERS.items():
        messages = prompt.format_messages(
            category=category,
            urgency="3",
            summary="Sample summary",
            ticket_content="Sample ticket text",
            policy_note="Sample policy note",
        )
        handlers_ok &= any("Sample ticket text" in str(m.content) for m in messages)
    checks.append(("All category handler prompts render", handlers_ok))

    checks.append(("All seven categories have a handler", set(CATEGORIES) == set(CATEGORY_HANDLERS)))
    checks.append(("Student fixture is found by ID", find_student("stu-1001") is not None))
    checks.append(("Unknown student is handled", find_student("STU-9999") is None))
    checks.append(("Fee tool returns a balance", "balance" in get_fee_status.invoke("STU-1001")))
    checks.append(("Course tool returns a schedule", "CS-201" in get_course_schedule.invoke("CS-201")))
    checks.append(("Hostel tool returns a room", "B-204" in get_hostel_details.invoke("STU-1001")))
    checks.append(("Late fee is capped at 150", '"late_fee": 150.0' in calculate_late_fee.invoke({"balance": 900, "days_late": 99})))
    checks.append(("Policy lookup is keyword-based", "late fee" in policy_hint("my fee payment").lower()))
    checks.append(("Policy tool returns handbook text", len(get_university_policy.invoke("exam")) > 50))
    checks.append(
        (
            "AQ keys are accepted",
            is_valid_key("AQ.DUMMYKEYDUMMYKEYDUMMYKEYDUMMYKEYDUMMYKEYDUMMYKEYDUMMY"),
        )
    )
    checks.append(
        (
            "AIza keys are accepted",
            is_valid_key("AIzaSyDUMMYKEYDUMMYKEYDUMMYKEYDUMMYKEY"),
        )
    )
    checks.append(
        (
            "A duplicated paste is repaired",
            normalize_key("AQ.ABC123AQ.ABC123") == "AQ.ABC123",
        )
    )
    checks.append(("Placeholder keys are rejected", not is_valid_key("AQ.your_key_here")))
    checks.append(
        (
            "Deprecated 2.5 model is upgraded",
            DEPRECATED_MODELS["gemini-2.5-flash"] == "gemini-3.5-flash-lite",
        )
    )
    checks.append(
        (
            "Gemini text blocks become plain text",
            to_text(
                [
                    {
                        "type": "text",
                        "text": "Hello from the agent.",
                        "extras": {"signature": "ignored"},
                    }
                ]
            )
            == "Hello from the agent.",
        )
    )
    checks.append(
        (
            "403 error explains API enabling",
            "Enable 'Generative Language API'" in friendly_error(Exception("403 PERMISSION_DENIED")),
        )
    )

    print("OFFLINE CHECKS")
    print("-" * 62)
    for label, passed in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {label}")
    print("-" * 62)
    print(f"{sum(ok for _, ok in checks)}/{len(checks)} checks passed")
    return all(ok for _, ok in checks)


def run_online(include_agent: bool = False) -> bool:
    """Run the real chains over all sample inputs and report the results."""
    from src.agent import get_agent, last_agent_text, used_tools
    from src.chains import batch_analyze, explain

    texts = [item["text"] for item in SAMPLE_TICKETS]
    key = api_key()
    analyses = batch_analyze(texts, key=key)

    print("ONLINE BATCH RESULTS")
    print("-" * 100)
    print(f"{'#':<3} {'Category':<22} {'Sentiment':<10} {'Urgency':<8} Expected")
    print("-" * 100)
    matches = 0
    for index, (sample, analysis) in enumerate(zip(SAMPLE_TICKETS, analyses), start=1):
        matches += analysis.category == sample["expected_category"]
        print(
            f"{index:<3} {analysis.category:<22} {analysis.sentiment:<10} "
            f"{analysis.urgency:<8} {sample['expected_category']}"
        )
    print("-" * 100)
    print(f"Category agreement: {matches}/{len(SAMPLE_TICKETS)}")
    print(f"Summary example: {analyses[0].summary}")

    routed = explain(texts[0], key=key)
    print("\nROUTED RESPONSE (first ticket)")
    print("-" * 100)
    print(routed["analysis"].model_dump_json(indent=2))
    print("\n" + routed["routed_response"])

    if include_agent:
        print("\nAGENT TOOL RUN")
        print("-" * 100)
        result = get_agent(key=key).invoke(
            {"messages": [("user", "What is the fee balance of STU-1002 and what policy applies?")]},
            config={"configurable": {"thread_id": "test_thread"}},
        )
        print("Tools used:", used_tools(result))
        print(last_agent_text(result))

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="CampusAssist test runner")
    parser.add_argument("--offline", action="store_true", help="run key-free checks only")
    parser.add_argument("--online", action="store_true", help="run the live batch test")
    parser.add_argument("--agent", action="store_true", help="also run one live agent turn")
    args = parser.parse_args()

    if args.offline:
        ok = run_offline()
    elif args.online or has_api_key():
        try:
            ok = run_online(include_agent=args.agent)
        except Exception as error:
            print(f"Online test failed: {friendly_error(error)}")
            ok = False
    else:
        print("No GOOGLE_API_KEY found - running offline checks only.")
        print("Add a key to .env to enable the online batch test.\n")
        ok = run_offline()

    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
