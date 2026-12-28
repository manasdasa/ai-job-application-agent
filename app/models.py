"""Pydantic models for jobs and for what Gemini sends back."""

from typing import Literal

from pydantic import BaseModel, Field


class Job(BaseModel):
    """One job in one format, no matter where it came from."""

    # None means the source did not give us this field.
    title: str | None = None
    company: str | None = None
    location: str | None = None
    description: str | None = None
    url: str | None = None
    source: Literal["file", "adzuna", "FAKE adzuna sample"]


class JobScore(BaseModel):
    """A match score from Gemini, or from --fake in offline mode."""

    # Score must stay between 0 and 1. Anything outside that range is rejected.
    score: float = Field(ge=0, le=1)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str


class TailoredBullet(BaseModel):
    """One reworded resume fact, and the ID of the fact it came from."""

    fact_id: str
    bullet: str = Field(min_length=1)


class TailoredResume(BaseModel):
    """The full tailoring reply: at most 3 bullets."""

    bullets: list[TailoredBullet] = Field(max_length=3)
