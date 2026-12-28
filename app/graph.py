"""Build the LangGraph, from fetching a job to saving the result."""

from langgraph.graph import END, START, StateGraph

from app.nodes import (
    fetch_job,
    human_review,
    normalize_job,
    save_result,
    score_job,
    tailor_resume,
)
from app.state import AgentState


def after_score(state: AgentState) -> str:
    """Continue only when the score is greater than 0.7.

    A score of exactly 0.7 stops the run.
    """
    score = state["score"]["score"]
    if score > 0.7:
        return "tailor_resume"
    return END


def after_review(state: AgentState) -> str:
    """Save only when a person approved the tailored bullets."""
    if state.get("approved"):
        return "save_result"
    return END


def build_graph(checkpointer):
    """Return a compiled graph that uses the given checkpointer."""
    builder = StateGraph(AgentState)
    builder.add_node("fetch_job", fetch_job)
    builder.add_node("normalize_job", normalize_job)
    builder.add_node("score_job", score_job)
    builder.add_node("tailor_resume", tailor_resume)
    builder.add_node("human_review", human_review)
    builder.add_node("save_result", save_result)

    builder.add_edge(START, "fetch_job")
    builder.add_edge("fetch_job", "normalize_job")
    builder.add_edge("normalize_job", "score_job")
    builder.add_conditional_edges(
        "score_job",
        after_score,
        {"tailor_resume": "tailor_resume", END: END},
    )
    builder.add_edge("tailor_resume", "human_review")
    builder.add_conditional_edges(
        "human_review",
        after_review,
        {"save_result": "save_result", END: END},
    )
    builder.add_edge("save_result", END)

    return builder.compile(checkpointer=checkpointer)
