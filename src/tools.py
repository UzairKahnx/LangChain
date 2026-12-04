"""Deterministic tools over clearly synthetic university records.

The LLM decides which tool to call; these ordinary Python functions decide
what the answer actually is. No real student data is present.
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.tools import tool

DATA_DIR = Path(__file__).resolve().parent / "data"


def _load_json(filename: str) -> dict:
    with (DATA_DIR / filename).open(encoding="utf-8") as handle:
        return json.load(handle)


STUDENTS = _load_json("students.json")
COURSES = _load_json("courses.json")
POLICIES = _load_json("policies.json")


def find_student(student_id: str) -> dict | None:
    """Return a synthetic student record by normalised ID, or None."""
    return STUDENTS.get(student_id.strip().upper())


def policy_hint(text: str) -> str:
    """Pick a relevant handbook note using transparent keyword matching."""
    lowered = text.lower()
    if any(word in lowered for word in ("fee", "payment", "refund", "paid", "bursar")):
        return POLICIES["fees"]
    if any(word in lowered for word in ("admission", "apply", "application", "offer")):
        return POLICIES["admissions"]
    if any(word in lowered for word in ("scholarship", "grant", "aid", "assistantship")):
        return POLICIES["scholarships"]
    if any(word in lowered for word in ("exam", "result", "grade", "resit")):
        return POLICIES["exams"]
    if any(word in lowered for word in ("hostel", "room", "dorm", "maintenance")):
        return POLICIES["hostel"]
    if any(word in lowered for word in ("course", "register", "enrol", "waitlist", "credit")):
        return POLICIES["registration"]
    return "No specific handbook note matched this message; answer generally."


@tool
def lookup_student(student_id: str) -> str:
    """Look up a synthetic student's name, programme, year and campus email."""
    record = find_student(student_id)
    if not record:
        return f"Student {student_id} was not found in the demo records."
    return json.dumps(
        {
            "student_id": student_id.strip().upper(),
            "name": record["name"],
            "program": record["program"],
            "year": record["year"],
            "campus_email": record["campus_email"],
        },
        ensure_ascii=False,
    )


@tool
def get_fee_status(student_id: str) -> str:
    """Get the fee balance, due date and late-fee rate for a synthetic student."""
    record = find_student(student_id)
    if not record:
        return f"Student {student_id} was not found in the demo records."
    return json.dumps(record["fees"], ensure_ascii=False)


@tool
def calculate_late_fee(balance: float, days_late: int) -> str:
    """Calculate the capped late fee at 5 per late day, maximum 150."""
    fee = min(max(days_late, 0) * 5.0, 150.0)
    return json.dumps(
        {"balance": balance, "days_late": max(days_late, 0), "late_fee": fee}
    )


@tool
def get_course_schedule(course_code: str) -> str:
    """Get the timetable, credits, prerequisites and seat count for a course code."""
    course = COURSES.get(course_code.strip().upper())
    if not course:
        return f"Course {course_code} was not found in the demo catalogue."
    return json.dumps({"course_code": course_code.strip().upper(), **course}, ensure_ascii=False)


@tool
def get_exam_timetable(course_code: str) -> str:
    """Get the scheduled exam date and venue for a course code."""
    course = COURSES.get(course_code.strip().upper())
    if not course:
        return f"Course {course_code} was not found in the demo catalogue."
    return json.dumps(
        {"course_code": course_code.strip().upper(), "exam": course["exam"]},
        ensure_ascii=False,
    )


@tool
def get_hostel_details(student_id: str) -> str:
    """Get hall, room and outstanding dues for a synthetic student."""
    record = find_student(student_id)
    if not record:
        return f"Student {student_id} was not found in the demo records."
    return json.dumps(record["hostel"], ensure_ascii=False)


@tool
def get_scholarship_status(student_id: str) -> str:
    """Get scholarship name, status, amount and disbursement date for a student."""
    record = find_student(student_id)
    if not record:
        return f"Student {student_id} was not found in the demo records."
    return json.dumps(record["scholarship"], ensure_ascii=False)


@tool
def get_university_policy(topic: str) -> str:
    """Fetch the handbook note for a topic such as fees, exams or hostel."""
    return policy_hint(topic)


TOOLS = [
    lookup_student,
    get_fee_status,
    calculate_late_fee,
    get_course_schedule,
    get_exam_timetable,
    get_hostel_details,
    get_scholarship_status,
    get_university_policy,
]
