"""Command line for the job application agent.

This program never submits a job application.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import ValidationError

from app.graph import build_graph
from app.jobs import job_warnings
from app.llm import set_fake_mode

THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
RESUME_PATH = Path("data/sample_resume.json")

# What to say when a step fails.
FAILED_MESSAGES = {
    "fetch_job": "Could not get the job. Nothing was scored or saved.",
    "normalize_job": "Could not read the job. Nothing was scored or saved.",
    "score_job": "Scoring failed. The run did not continue to tailoring.",
    "tailor_resume": "Tailoring failed. The run did not reach review. Nothing was saved.",
}


def db_path() -> str:
    """SQLite file for checkpoints. Tests can point this at a temp file."""
    return os.environ.get("JOB_AGENT_DB", "checkpoints.sqlite")


def valid_thread_id(thread_id: str) -> bool:
    """Thread IDs become file names, so keep them simple."""
    return bool(THREAD_ID_PATTERN.fullmatch(thread_id))


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def thread_exists(graph, thread_id: str) -> bool:
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    return snapshot.created_at is not None


def waiting_for_review(snapshot) -> bool:
    return snapshot.next == ("human_review",)


def load_resume(path: Path) -> dict | None:
    """Load a resume file. Print a clear message and return None if it is not usable."""
    if not path.is_file():
        print(f"Resume file not found: {path}")
        return None
    try:
        resume = load_json(path)
    except json.JSONDecodeError as error:
        print(f"Resume file is not valid JSON: {error}")
        return None
    facts = resume.get("facts") if isinstance(resume, dict) else None
    if not isinstance(facts, list) or not facts or not all(isinstance(f, str) for f in facts):
        print('Resume file needs a "facts" list with at least one line of text.')
        return None
    return resume


def print_bullets(bullets: list) -> None:
    """Print each new bullet next to its original fact."""
    print("  tailored bullets:")
    if not bullets:
        print("    (none)")
    for item in bullets:
        # Runs paused before Stage 3 stored plain text facts.
        if isinstance(item, str):
            print(f"    {item}")
            continue
        print(f"    [{item['fact_id']}] new:      {item['bullet']}")
        print(f"         original: {item['original']}")


def print_job(job: dict) -> None:
    """Print the job details, but not the long description."""
    print("job:")
    for field in ("title", "company", "location", "url", "source"):
        print(f"  {field}: {job.get(field) or '(not given)'}")


def print_warnings(warnings: list[str]) -> None:
    for warning in warnings:
        print(f"  WARNING: {warning}")


def print_run(graph, thread_id: str) -> None:
    """Print the run log, the score, and whether the run is paused, failed, or finished."""
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    run_log = snapshot.values.get("run_log", [])
    print("run_log:")
    if run_log:
        for line in run_log:
            print(f"  {line}")
    else:
        print("  (empty)")

    job = snapshot.values.get("job") or {}
    if job:
        print_job(job)

    score = snapshot.values.get("score") or {}
    if score:
        print("score:")
        print(f"  score: {score.get('score')}")
        print(f"  matched_skills: {score.get('matched_skills')}")
        print(f"  missing_skills: {score.get('missing_skills')}")
        print(f"  reasoning: {score.get('reasoning')}")

    if snapshot.next and not waiting_for_review(snapshot):
        # The run stopped on an error partway, so it is not waiting for a person.
        print(f"status: failed at {snapshot.next[0]}. Start again with a new thread ID.")
    elif snapshot.next:
        print("status: paused")
        if snapshot.tasks and snapshot.tasks[0].interrupts:
            review = snapshot.tasks[0].interrupts[0].value
            print("waiting for review:")
            print_warnings(review.get("warnings", []))
            print(f"  job title: {review.get('job_title') or '(not given)'}")
            print(f"  score: {review.get('score')}")
            print_bullets(review.get("tailored_bullets", []))
    else:
        print("status: finished")
        # A low score never reaches review, so show the warnings here too.
        print_warnings(job_warnings(job))


def cmd_start(
    job_path: str | None,
    thread_id: str,
    fake: bool = False,
    resume_path: str = str(RESUME_PATH),
    query: str | None = None,
    where: str = "",
    pick: int = 1,
) -> int:
    if not valid_thread_id(thread_id):
        print("Thread ID may only use letters, numbers, dashes, and underscores.")
        return 1

    # Only describe the job here. The fetch_job node does the fetching.
    if query is not None:
        if pick < 1:
            print("--pick must be 1 or higher.")
            return 1
        job_request = {"query": query, "where": where, "pick": pick}
    else:
        if not Path(job_path).is_file():
            print(f"Job file not found: {job_path}")
            return 1
        job_request = {"path": job_path}

    resume = load_resume(Path(resume_path))
    if resume is None:
        return 1
    config = {"configurable": {"thread_id": thread_id}}

    set_fake_mode(fake)
    if fake:
        print("FAKE mode is on. Gemini and Adzuna will not be called.")
        if query is not None:
            print("FAKE jobs come from data/sample_adzuna.json. --query and --where are ignored.")

    with SqliteSaver.from_conn_string(db_path()) as saver:
        graph = build_graph(saver)
        # Reusing a thread ID would mix the old run_log with a new run.
        if thread_exists(graph, thread_id):
            print(f"Thread ID already exists: {thread_id}. Pick a new one.")
            return 1

        start_state = {
            "job_request": job_request,
            "raw_job": {},
            "job_source": "",
            "job": {},
            "resume": resume,
            "score": {},
            "tailored_bullets": [],
            "approved": False,
            "run_log": [],
        }
        try:
            graph.invoke(start_state, config)
        except Exception as error:
            # "next" is the step that did not finish, so it tells us what failed.
            failed_step = "".join(graph.get_state(config).next)
            print(FAILED_MESSAGES.get(failed_step, "The run failed."))
            if isinstance(error, ValidationError):
                print("Pydantic rejected the reply.")
            print(error)
            return 1

        print_run(graph, thread_id)
    return 0


def cmd_resume(thread_id: str, decision: str) -> int:
    if not valid_thread_id(thread_id):
        print("Thread ID may only use letters, numbers, dashes, and underscores.")
        return 1

    if decision not in ("approve", "reject"):
        print('Decision must be "approve" or "reject".')
        return 1

    config = {"configurable": {"thread_id": thread_id}}

    with SqliteSaver.from_conn_string(db_path()) as saver:
        graph = build_graph(saver)
        if not thread_exists(graph, thread_id):
            print(f"No run found for thread ID: {thread_id}")
            return 1

        snapshot = graph.get_state(config)
        if not waiting_for_review(snapshot):
            print(f"Thread {thread_id} is not waiting for review.")
            print_run(graph, thread_id)
            return 1

        graph.invoke(Command(resume=decision), config)
        print_run(graph, thread_id)
    return 0


def cmd_status(thread_id: str) -> int:
    if not valid_thread_id(thread_id):
        print("Thread ID may only use letters, numbers, dashes, and underscores.")
        return 1

    with SqliteSaver.from_conn_string(db_path()) as saver:
        graph = build_graph(saver)
        if not thread_exists(graph, thread_id):
            print(f"No run found for thread ID: {thread_id}")
            return 1
        print_run(graph, thread_id)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Job application agent. Gemini scores and tailors. Nothing is submitted."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start", help="Start a new run")
    # Exactly one of these two is needed.
    job_source = start.add_mutually_exclusive_group(required=True)
    job_source.add_argument("--job", help="Local job file.")
    job_source.add_argument("--query", help='Adzuna search words, such as "data analyst".')
    start.add_argument("--where", default="", help="Place for --query, such as Dallas.")
    start.add_argument("--pick", type=int, default=1, help="Which --query result to use.")
    start.add_argument("--thread-id", required=True)
    start.add_argument(
        "--fake",
        action="store_true",
        help="Fetch, score, and tailor offline. Output is labeled FAKE.",
    )
    start.add_argument(
        "--resume",
        default=str(RESUME_PATH),
        help="Resume file to use, such as data/my_resume.json.",
    )

    resume = sub.add_parser("resume", help="Approve or reject a paused run")
    resume.add_argument("--thread-id", required=True)
    resume.add_argument("--decision", required=True)

    status = sub.add_parser("status", help="Show a run")
    status.add_argument("--thread-id", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Load .env for Gemini and Adzuna settings. Do not print the file.
    load_dotenv()
    args = build_parser().parse_args(argv)
    if args.command == "start":
        return cmd_start(
            args.job,
            args.thread_id,
            fake=args.fake,
            resume_path=args.resume,
            query=args.query,
            where=args.where,
            pick=args.pick,
        )
    if args.command == "resume":
        return cmd_resume(args.thread_id, args.decision)
    return cmd_status(args.thread_id)


if __name__ == "__main__":
    sys.exit(main())
