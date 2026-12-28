"""Graph state shared by every node."""

import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict):
    """Data that moves through the graph.

    run_log uses operator.add so each node can append lines
    instead of replacing the whole list.
    """

    # What to fetch: {"path": ...} or {"query": ..., "where": ..., "pick": ...}.
    job_request: dict
    # The job exactly as fetched, and where it came from.
    raw_job: dict
    job_source: str
    # The clean job from Job.model_dump(). Later steps and Gemini use this one.
    job: dict
    resume: dict
    # Stored as a plain dict from JobScore.model_dump().
    score: dict
    # Each item has fact_id, bullet, and original (the untouched resume fact).
    tailored_bullets: list[dict]
    approved: bool
    run_log: Annotated[list[str], operator.add]
