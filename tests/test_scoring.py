"""Stage 2 scoring tests. These use fake Gemini replies and never call the network."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.llm import score_with_gemini, set_fake_mode
from main import cmd_start


ROOT = Path(__file__).resolve().parents[1]
RESUME = json.loads((ROOT / "data" / "sample_resume.json").read_text(encoding="utf-8"))
JOB_HIGH = json.loads((ROOT / "data" / "job_high.json").read_text(encoding="utf-8"))

VALID_REPLY = {
    "score": 0.82,
    "matched_skills": ["Python", "SQL"],
    "missing_skills": [],
    "reasoning": "The resume lists Python APIs and SQL.",
}


class FakeStructuredLLM:
    """Stand-in for Gemini structured output."""

    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error

    def invoke(self, prompt):
        if self.error is not None:
            raise self.error
        return self.reply


@pytest.fixture(autouse=True)
def no_fake_mode_and_no_real_client(monkeypatch):
    """Scoring tests talk to a fake reply, not --fake mode and not real Gemini."""
    set_fake_mode(False)

    def blocked(*args, **kwargs):
        raise RuntimeError("Tests must not call Gemini.")

    monkeypatch.setattr("app.llm.get_llm", blocked)
    yield
    set_fake_mode(False)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    db = tmp_path / "checkpoints.sqlite"
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setenv("JOB_AGENT_DB", str(db))
    monkeypatch.setenv("JOB_AGENT_OUTPUTS", str(outputs))
    monkeypatch.chdir(ROOT)
    return {"db": db, "outputs": outputs}


def test_valid_reply(monkeypatch):
    monkeypatch.setattr(
        "app.llm.get_structured_llm",
        lambda: FakeStructuredLLM(reply=VALID_REPLY),
    )
    result = score_with_gemini(RESUME, JOB_HIGH)
    assert result.score == 0.82
    assert result.matched_skills == ["Python", "SQL"]
    assert result.reasoning == VALID_REPLY["reasoning"]


def test_score_above_1_from_gemini_is_rejected(monkeypatch):
    bad = dict(VALID_REPLY)
    bad["score"] = 1.5
    monkeypatch.setattr(
        "app.llm.get_structured_llm",
        lambda: FakeStructuredLLM(reply=bad),
    )
    with pytest.raises(ValidationError):
        score_with_gemini(RESUME, JOB_HIGH)


def test_missing_field_is_rejected(monkeypatch):
    bad = dict(VALID_REPLY)
    del bad["missing_skills"]
    monkeypatch.setattr(
        "app.llm.get_structured_llm",
        lambda: FakeStructuredLLM(reply=bad),
    )
    with pytest.raises(ValidationError):
        score_with_gemini(RESUME, JOB_HIGH)


def test_gemini_error_stops_before_tailoring(workdir, monkeypatch, capsys):
    monkeypatch.setattr(
        "app.llm.get_structured_llm",
        lambda: FakeStructuredLLM(error=RuntimeError("Gemini is unavailable")),
    )
    job_path = str(ROOT / "data" / "job_high.json")
    assert cmd_start(job_path, "gemini-error-1", fake=False) == 1
    output = capsys.readouterr().out
    assert "did not continue to tailoring" in output
    assert "Gemini is unavailable" in output
    assert list(workdir["outputs"].glob("*.json")) == []


def test_fake_flag_makes_no_network_call(workdir, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise AssertionError("Gemini was called during --fake")

    monkeypatch.setattr("app.llm.score_with_gemini", boom)
    monkeypatch.setattr("app.llm.get_structured_llm", boom)
    monkeypatch.setattr("app.llm.tailor_with_gemini", boom)
    monkeypatch.setattr("app.llm.get_tailor_llm", boom)
    # Also block every outgoing connection, not just our own functions.
    monkeypatch.setattr("socket.socket.connect", boom)
    job_path = str(ROOT / "data" / "job_high.json")
    assert cmd_start(job_path, "fake-1", fake=True) == 0
    output = capsys.readouterr().out
    assert "score_job: FAKE" in output
    assert "tailor_resume: FAKE" in output
    assert "status: paused" in output
