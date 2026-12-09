"""Pydantic schemas for predictable, dashboard-ready model output."""

from typing import Literal

from pydantic import BaseModel, Field

CATEGORIES = (
    "Admissions",
    "Fees & Payments",
    "Course Registration",
    "Exams & Results",
    "Hostel & Facilities",
    "Scholarships",
    "Other",
)


class TicketAnalysis(BaseModel):
    """Structured triage result produced by the analysis chain."""

    category: Literal[
        "Admissions",
        "Fees & Payments",
        "Course Registration",
        "Exams & Results",
        "Hostel & Facilities",
        "Scholarships",
        "Other",
    ] = Field(description="The single best-matching support category.")

    sentiment: Literal["Positive", "Neutral", "Negative"] = Field(
        description="Tone of the student's message."
    )

    urgency: int = Field(
        ge=1,
        le=5,
        description="1 = informational, 3 = needs attention, 5 = blocking or deadline today.",
    )

    summary: str = Field(
        description="One neutral sentence summarising what the student needs."
    )

    suggested_team: str = Field(
        description="Internal office best placed to resolve the ticket."
    )

    needs_human_review: bool = Field(
        description="True when money, personal records, or safety is involved."
    )
