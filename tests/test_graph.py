"""Graph tests. Scoring uses --fake so Gemini is never called."""

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import ValidationError

from app.checks import number_facts
from app.graph import build_graph
from app.llm import set_fake_mode
from app.models import JobScore
from main import cmd_resume, cmd_start


ROOT = Path(__file__).resolve().parents[1]
RESUME = json.loads((ROOT / "data" / "sample_resume.json").read_text(encoding="utf-8"))
JOB_HIGH = ROOT / "data" / "job_high.json"
JOB_LOW = ROOT / "data" / "job_low.json"


@pytest.fixture(autouse=True)
def block_real_gemini(monkeypatch):
    """Safety net: tests must never build a real Gemini client."""

    def blocked(*args, **kwargs):
        raise RuntimeError("Tests must not call Gemini.")

    monkeypatch.setattr("app.llm.get_llm", blocked)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Keep the real checkpoints.sqlite and outputs/ folder out of the tests."""
    db = tmp_path / "checkpoints.sqlite"
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setenv("JOB_AGENT_DB", str(db))
    monkeypatch.setenv("JOB_AGENT_OUTPUTS", str(outputs))
    monkeypatch.chdir(ROOT)
    # Graph tests use the offline fake score from each job file.
    set_fake_mode(True)
    yield {"db": db, "outputs": outputs, "tmp": tmp_path}
    set_fake_mode(False)


def start_state(job_path: Path) -> dict:
    return {
        "job_request": {"path": str(job_path)},
        "resume": RESUME,
        "score": {},
        "tailored_bullets": [],
        "approved": False,
        "run_log": [],
    }


def config_for(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def test_high_score_pauses_and_saves_nothing(workdir):
    with SqliteSaver.from_conn_string(str(workdir["db"])) as saver:
        graph = build_graph(saver)
        graph.invoke(start_state(JOB_HIGH), config_for("high-1"))
        snapshot = graph.get_state(config_for("high-1"))

    assert snapshot.next == ("human_review",)
    assert list(workdir["outputs"].glob("*.json")) == []


def test_approve_saves_the_file(workdir):
    with SqliteSaver.from_conn_string(str(workdir["db"])) as saver:
        graph = build_graph(saver)
        graph.invoke(start_state(JOB_HIGH), config_for("approve-1"))
        graph.invoke(Command(resume="approve"), config_for("approve-1"))
        snapshot = graph.get_state(config_for("approve-1"))

    saved = workdir["outputs"] / "approve-1.json"
    assert saved.is_file()
    payload = json.loads(saved.read_text(encoding="utf-8"))
    assert payload["approved"] is True
    assert snapshot.next == ()


def test_reject_saves_nothing(workdir):
    with SqliteSaver.from_conn_string(str(workdir["db"])) as saver:
        graph = build_graph(saver)
        graph.invoke(start_state(JOB_HIGH), config_for("reject-1"))
        graph.invoke(Command(resume="reject"), config_for("reject-1"))
        snapshot = graph.get_state(config_for("reject-1"))

    assert snapshot.next == ()
    assert list(workdir["outputs"].glob("*.json")) == []


def test_low_score_skips_tailoring_and_review(workdir):
    with SqliteSaver.from_conn_string(str(workdir["db"])) as saver:
        graph = build_graph(saver)
        graph.invoke(start_state(JOB_LOW), config_for("low-1"))
        snapshot = graph.get_state(config_for("low-1"))

    assert snapshot.next == ()
    assert snapshot.values["tailored_bullets"] == []
    assert "human_review" not in " ".join(snapshot.values["run_log"])
    assert list(workdir["outputs"].glob("*.json")) == []


def test_exactly_0_7_stops(workdir):
    job = json.loads(JOB_HIGH.read_text(encoding="utf-8"))
    job["fake_score"] = 0.7
    job_path = workdir["tmp"] / "job_edge.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    with SqliteSaver.from_conn_string(str(workdir["db"])) as saver:
        graph = build_graph(saver)
        graph.invoke(start_state(job_path), config_for("edge-1"))
        snapshot = graph.get_state(config_for("edge-1"))

    assert snapshot.next == ()
    assert snapshot.values["score"]["score"] == 0.7
    assert snapshot.values["tailored_bullets"] == []


def test_score_above_1_is_rejected_by_pydantic():
    with pytest.raises(ValidationError):
        JobScore(
            score=1.1,
            matched_skills=[],
            missing_skills=[],
            reasoning="too high",
        )


def test_every_bullet_carries_its_true_original_fact(workdir):
    with SqliteSaver.from_conn_string(str(workdir["db"])) as saver:
        graph = build_graph(saver)
        graph.invoke(start_state(JOB_HIGH), config_for("facts-1"))
        snapshot = graph.get_state(config_for("facts-1"))

    bullets = snapshot.values["tailored_bullets"]
    facts = number_facts(RESUME)
    assert bullets
    assert len(bullets) <= 3
    # Bullets may be reworded now, but the original must match the resume exactly.
    for item in bullets:
        assert item["original"] == facts[item["fact_id"]]


def test_paused_run_resumes_after_db_reopen(workdir):
    with SqliteSaver.from_conn_string(str(workdir["db"])) as saver:
        graph = build_graph(saver)
        graph.invoke(start_state(JOB_HIGH), config_for("reopen-1"))
        snapshot = graph.get_state(config_for("reopen-1"))
        assert snapshot.next == ("human_review",)

    # The first saver is closed, like exiting the program.
    with SqliteSaver.from_conn_string(str(workdir["db"])) as saver:
        graph = build_graph(saver)
        graph.invoke(Command(resume="approve"), config_for("reopen-1"))
        snapshot = graph.get_state(config_for("reopen-1"))

    assert snapshot.next == ()
    assert (workdir["outputs"] / "reopen-1.json").is_file()


def test_start_refuses_reused_thread_id(workdir, capsys):
    job_path = str(ROOT / "data" / "job_high.json")
    assert cmd_start(job_path, "reuse-1", fake=True) == 0
    capsys.readouterr()

    assert cmd_start(job_path, "reuse-1", fake=True) == 1
    output = capsys.readouterr().out
    assert "already exists" in output


def test_resume_handles_unknown_thread_id(workdir, capsys):
    assert cmd_resume("missing-thread", "approve") == 1
    output = capsys.readouterr().out
    assert "No run found" in output
