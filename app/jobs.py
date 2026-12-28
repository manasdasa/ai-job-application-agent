"""Get one job from a local file or Adzuna, and turn it into one simple format."""

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

from app.models import Job

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/us/search/1"
FAKE_ADZUNA_PATH = Path("data/sample_adzuna.json")
MAX_RESULTS = 20


class JobFetchError(Exception):
    """A fetch problem with a message that is safe to print and save."""


def read_job_file(path: str) -> dict:
    """Read one job from a local JSON file."""
    try:
        job = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise JobFetchError(f"Job file is not valid JSON: {path}") from None
    if not isinstance(job, dict):
        raise JobFetchError(f"Job file must hold one job: {path}")
    return job


def search_adzuna(query: str, where: str) -> list[dict]:
    """Search Adzuna and return the list of jobs.

    The request URL contains the API key, and so does the text of errors from
    the requests library. So we never repeat that text. We write our own messages.
    """
    load_dotenv()
    app_id = os.environ.get("ADZUNA_APP_ID", "")
    app_key = os.environ.get("ADZUNA_APP_KEY", "")
    if not app_id or not app_key:
        raise JobFetchError("Missing ADZUNA_APP_ID or ADZUNA_APP_KEY. Add them to .env.")

    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "where": where,
        "results_per_page": MAX_RESULTS,
        "content-type": "application/json",
    }
    try:
        response = requests.get(ADZUNA_URL, params=params, timeout=15)
    except requests.Timeout:
        raise JobFetchError("Adzuna took too long to answer. Try again later.") from None
    except requests.RequestException:
        raise JobFetchError("Could not reach Adzuna. Check your connection.") from None

    if response.status_code in (401, 403):
        raise JobFetchError("Adzuna rejected the API key. Check the two ADZUNA lines in .env.")
    if response.status_code == 429:
        raise JobFetchError("Adzuna rate limit reached. Wait a while, then try again.")
    if response.status_code != 200:
        raise JobFetchError(f"Adzuna returned an error (HTTP {response.status_code}).")

    try:
        return get_results(response.json())
    except ValueError:
        raise JobFetchError("Adzuna sent a reply that is not valid JSON.") from None


def read_fake_adzuna() -> list[dict]:
    """Read the made-up Adzuna reply. Used by --fake, with no network."""
    return get_results(json.loads(FAKE_ADZUNA_PATH.read_text(encoding="utf-8")))


def get_results(reply) -> list[dict]:
    """Take the job list out of an Adzuna reply."""
    results = reply.get("results") if isinstance(reply, dict) else None
    if not isinstance(results, list):
        raise JobFetchError("Adzuna sent a reply in an unexpected format.")
    return results


def pick_job(results: list[dict], pick: int) -> dict:
    """Pick one job from the list. --pick 1 means the first job."""
    if not results:
        raise JobFetchError("No jobs found. Try a different --query or --where.")
    if pick > len(results):
        raise JobFetchError(
            f"--pick {pick} is too high. This search returned {len(results)} job(s), "
            f"and at most {MAX_RESULTS} are fetched."
        )
    return results[pick - 1]


def clean_text(value) -> str | None:
    """Return trimmed text, or None if it is missing or blank."""
    # Adzuna wraps company and location like {"display_name": "Acme"}.
    if isinstance(value, dict):
        value = value.get("display_name")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def to_job(raw: dict, source: str) -> Job:
    """Copy only the known fields. Extras like fake_score are left behind."""
    return Job(
        title=clean_text(raw.get("title")),
        company=clean_text(raw.get("company")),
        location=clean_text(raw.get("location")),
        description=clean_text(raw.get("description")),
        # Adzuna calls the link redirect_url.
        url=clean_text(raw.get("redirect_url")) or clean_text(raw.get("url")),
        source=source,
    )


def job_warnings(job: dict) -> list[str]:
    """Things a person should know before trusting the score."""
    warnings = []
    if not job.get("description"):
        warnings.append("This job has no description, so the score is based on very little.")
    elif "adzuna" in job.get("source", ""):
        warnings.append(
            "Adzuna shortens descriptions. The full posting was NOT read, so the score "
            "may miss requirements. Open the link and read it before you approve."
        )
    return warnings
