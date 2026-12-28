"""The six graph nodes."""

import json
import os
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from app.checks import find_problem, number_facts
from app.jobs import (
    job_warnings,
    pick_job,
    read_fake_adzuna,
    read_job_file,
    search_adzuna,
    to_job,
)
from app.llm import is_fake_mode, score_match, tailor_facts
from app.state import AgentState


def _outputs_dir() -> Path:
    """Where approved results are written. Tests can point this at a temp folder."""
    return Path(os.environ.get("JOB_AGENT_OUTPUTS", "outputs"))


def fetch_job(state: AgentState) -> dict:
    """Get one job from a local file, from Adzuna, or from the fake Adzuna file."""
    request = state["job_request"]
    if "path" in request:
        return {
            "raw_job": read_job_file(request["path"]),
            "job_source": "file",
            "run_log": [f"fetch_job: read local file {request['path']}"],
        }

    if is_fake_mode():
        source = "FAKE adzuna sample"
        results = read_fake_adzuna()
    else:
        source = "adzuna"
        results = search_adzuna(request["query"], request["where"])
    return {
        "raw_job": pick_job(results, request["pick"]),
        "job_source": source,
        "run_log": [f"fetch_job: picked job {request['pick']} of {len(results)} from {source}"],
    }


def normalize_job(state: AgentState) -> dict:
    """Turn the fetched job into the one format every later step uses."""
    job = to_job(state["raw_job"], state["job_source"]).model_dump()
    missing = [field for field, value in job.items() if value is None]
    return {
        "job": job,
        "run_log": [f"normalize_job: missing fields: {', '.join(missing) or 'none'}"],
    }


def score_job(state: AgentState) -> dict:
    """Score the job with Gemini, or with --fake. Pydantic checks the result."""
    # fake_score comes from the raw job. The clean job never contains it.
    checked = score_match(
        state["resume"], state["job"], fake_score=state["raw_job"].get("fake_score")
    )
    label = "FAKE" if is_fake_mode() else "Gemini"
    return {
        "score": checked.model_dump(),
        "run_log": [f"score_job: {label} score {checked.score}"],
    }


def tailor_resume(state: AgentState) -> dict:
    """Reword up to 3 resume facts, then check every bullet in code."""
    facts = number_facts(state["resume"])
    reply = tailor_facts(facts, state["job"])

    kept = []
    problems = []
    for item in reply.bullets:
        # No real fact behind this bullet, so there is nothing safe to show.
        if item.fact_id not in facts:
            problems.append(f"tailor_resume: dropped a bullet, no such fact {item.fact_id}")
            continue

        original = facts[item.fact_id]
        bullet = item.bullet
        problem = find_problem(bullet, original, state["score"]["missing_skills"])
        if problem:
            # The fact is real but the rewording is not safe. Use the fact as written.
            bullet = original
            problems.append(f"tailor_resume: used original {item.fact_id}, {problem}")
        kept.append({"fact_id": item.fact_id, "bullet": bullet, "original": original})

    label = "FAKE" if is_fake_mode() else "Gemini"
    return {
        "tailored_bullets": kept,
        "run_log": [f"tailor_resume: {label} tailoring, kept {len(kept)} bullets"] + problems,
    }


def human_review(state: AgentState) -> dict:
    """Pause and wait for approve or reject.

    This node runs again from the top after resume, so interrupt()
    must be the first thing that happens. No file writes before that.
    """
    decision = interrupt(
        {
            "job_title": state["job"].get("title"),
            "warnings": job_warnings(state["job"]),
            "score": state["score"],
            # Each bullet carries its original fact, so a person can compare them.
            "tailored_bullets": state["tailored_bullets"],
        }
    )
    if decision not in ("approve", "reject"):
        raise ValueError('Decision must be "approve" or "reject".')
    approved = decision == "approve"
    return {
        "approved": approved,
        "run_log": [f"human_review: {decision}"],
    }


def save_result(state: AgentState, config: RunnableConfig) -> dict:
    """Write outputs/<thread_id>.json. Safe to run more than once."""
    thread_id = config["configurable"]["thread_id"]
    out_dir = _outputs_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{thread_id}.json"
    payload = {
        "thread_id": thread_id,
        "job_title": state["job"].get("title"),
        "job_url": state["job"].get("url"),
        "job_source": state["job"].get("source"),
        "warnings": job_warnings(state["job"]),
        "score": state["score"],
        "tailored_bullets": state["tailored_bullets"],
        "approved": state["approved"],
    }
    # Overwriting the same file with the same data is safe if this node runs twice.
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "run_log": [f"save_result: wrote {path}"],
    }
