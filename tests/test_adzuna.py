"""Stage 4 job fetching tests. Adzuna and Gemini replies are fake."""

import json
from pathlib import Path

import pytest
import requests

from app.jobs import to_job
from app.llm import set_fake_mode
from main import cmd_resume, cmd_start, cmd_status, main


ROOT = Path(__file__).resolve().parents[1]
SECRET_ID = "test-id-SECRET"
SECRET_KEY = "test-key-SECRET"

NORMAL_JOB = {
    "title": "Data Analyst",
    "company": {"display_name": "Test Company"},
    "location": {"display_name": "Dallas, Dallas County", "area": ["US", "Texas"]},
    "description": "Write SQL queries and...",
    "redirect_url": "https://example.com/job-1",
}


class FakeResponse:
    """Stand-in for a reply from the requests library."""

    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self.body = body

    def json(self):
        if self.body is None:
            raise ValueError("not JSON")
        return self.body


class FakeLLM:
    """Stand-in for Gemini that remembers the prompts it was sent."""

    def __init__(self, reply, prompts):
        self.reply = reply
        self.prompts = prompts

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    """Use temporary files and fake keys, and block real Gemini and Adzuna calls."""

    def blocked(*args, **kwargs):
        raise AssertionError("Tests must not call the network.")

    monkeypatch.setenv("JOB_AGENT_DB", str(tmp_path / "checkpoints.sqlite"))
    monkeypatch.setenv("JOB_AGENT_OUTPUTS", str(tmp_path / "outputs"))
    monkeypatch.setenv("ADZUNA_APP_ID", SECRET_ID)
    monkeypatch.setenv("ADZUNA_APP_KEY", SECRET_KEY)
    monkeypatch.setattr("app.llm.get_llm", blocked)
    monkeypatch.setattr("app.jobs.requests.get", blocked)
    monkeypatch.setattr("socket.socket.connect", blocked)
    monkeypatch.chdir(ROOT)
    yield
    set_fake_mode(False)


def fake_adzuna(monkeypatch, response):
    """Make requests.get return a fake reply, or raise a fake error."""

    def get(url, params, timeout):
        assert timeout
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr("app.jobs.requests.get", get)


def fake_gemini(monkeypatch, score):
    """Make Gemini return fixed replies. Returns the list of prompts it was sent."""
    prompts = []
    score_reply = {
        "score": score, "matched_skills": [], "missing_skills": [], "reasoning": "ok",
    }
    tailor_reply = {"bullets": []}
    monkeypatch.setattr("app.llm.get_structured_llm", lambda: FakeLLM(score_reply, prompts))
    monkeypatch.setattr("app.llm.get_tailor_llm", lambda: FakeLLM(tailor_reply, prompts))
    return prompts


def saved_bytes(tmp_path):
    """Everything written to the checkpoint database, including its side files."""
    return b"".join(path.read_bytes() for path in tmp_path.glob("checkpoints.sqlite*"))


def test_normal_adzuna_job(monkeypatch, tmp_path, capsys):
    # Test-only fields are added here to prove they never reach Gemini.
    job = {**NORMAL_JOB, "fake_score": 0.8317, "reason": "TEST ONLY REASON"}
    fake_adzuna(monkeypatch, FakeResponse(body={"results": [job]}))
    prompts = fake_gemini(monkeypatch, score=0.9)

    assert cmd_start(None, "normal", query="data analyst", where="Dallas") == 0
    output = capsys.readouterr().out
    assert "status: paused" in output
    assert "company: Test Company" in output
    assert "WARNING: Adzuna shortens descriptions. The full posting was NOT read" in output

    # One scoring prompt and one tailoring prompt.
    assert len(prompts) == 2
    for prompt in prompts:
        assert "Write SQL queries and..." in prompt
        for hidden in ("fake_score", "0.8317", "TEST ONLY REASON", SECRET_KEY):
            assert hidden not in prompt
    assert SECRET_KEY not in output
    assert SECRET_KEY.encode() not in saved_bytes(tmp_path)


def test_low_score_still_shows_the_warning(monkeypatch, capsys):
    fake_adzuna(monkeypatch, FakeResponse(body={"results": [NORMAL_JOB]}))
    fake_gemini(monkeypatch, score=0.2)
    assert cmd_start(None, "low", query="data analyst") == 0
    output = capsys.readouterr().out
    assert "status: finished" in output
    assert "The full posting was NOT read" in output


def test_missing_fields_become_none():
    job = to_job({"title": "Data Analyst", "company": {}, "description": "  "}, "adzuna")
    assert job.title == "Data Analyst"
    assert job.company is None
    assert job.location is None
    assert job.description is None
    assert job.url is None


def test_local_file_uses_the_same_format():
    raw = {"title": "Analyst", "company": "Acme", "url": "https://example.com", "fake_score": 1}
    job = to_job(raw, "file").model_dump()
    assert job == {
        "title": "Analyst",
        "company": "Acme",
        "location": None,
        "description": None,
        "url": "https://example.com",
        "source": "file",
    }


def test_no_results(monkeypatch, capsys):
    fake_adzuna(monkeypatch, FakeResponse(body={"results": []}))
    assert cmd_start(None, "none", query="zzz") == 1
    assert "No jobs found" in capsys.readouterr().out


@pytest.mark.parametrize("pick, message", [(2, "--pick 2 is too high"), (0, "1 or higher")])
def test_bad_pick(monkeypatch, capsys, pick, message):
    fake_adzuna(monkeypatch, FakeResponse(body={"results": [NORMAL_JOB]}))
    assert cmd_start(None, "pick", query="data analyst", pick=pick) == 1
    assert message in capsys.readouterr().out


# Real errors from requests contain the full URL, so these fake ones do too.
URL_WITH_KEY = f"https://api.adzuna.com/x?app_id={SECRET_ID}&app_key={SECRET_KEY}"


@pytest.mark.parametrize(
    "response, message",
    [
        (requests.ConnectionError(f"failed: {URL_WITH_KEY}"), "Could not reach Adzuna"),
        (requests.Timeout(f"timed out: {URL_WITH_KEY}"), "took too long"),
        (FakeResponse(401, {"display": URL_WITH_KEY}), "rejected the API key"),
        (FakeResponse(429, {"display": URL_WITH_KEY}), "rate limit"),
        (FakeResponse(500, {"display": URL_WITH_KEY}), "HTTP 500"),
        (FakeResponse(200, None), "not valid JSON"),
        (FakeResponse(200, {"display": URL_WITH_KEY}), "unexpected format"),
    ],
    ids=["connection", "timeout", "bad-key", "rate-limit", "server", "not-json", "odd-reply"],
)
def test_errors_never_reveal_the_key(monkeypatch, tmp_path, capsys, response, message):
    fake_adzuna(monkeypatch, response)
    assert cmd_start(None, "error", query="data analyst") == 1
    cmd_status("error")
    output = "".join(capsys.readouterr())
    assert message in output
    assert "status: failed at fetch_job" in output
    # LangGraph saves error text in the database, so check there too.
    for secret in (SECRET_ID, SECRET_KEY):
        assert secret not in output
        assert secret.encode() not in saved_bytes(tmp_path)


def test_missing_key_gives_a_clear_message(monkeypatch, capsys):
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    assert cmd_start(None, "no-key", query="data analyst") == 1
    assert "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY" in capsys.readouterr().out


def test_fake_query_runs_offline_to_save(tmp_path, capsys):
    # The setup fixture blocks every network connection.
    args = ["start", "--fake", "--query", "data analyst", "--thread-id", "fake-query"]
    assert main(args) == 0
    assert "source: FAKE adzuna sample" in capsys.readouterr().out
    assert cmd_resume("fake-query", "approve") == 0

    saved = json.loads((tmp_path / "outputs" / "fake-query.json").read_text(encoding="utf-8"))
    assert saved["job_source"] == "FAKE adzuna sample"
    assert "NOT read" in saved["warnings"][0]
