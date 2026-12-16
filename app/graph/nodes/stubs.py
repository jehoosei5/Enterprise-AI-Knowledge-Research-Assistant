"""Placeholders so every route runs end to end. Each one is replaced by a real agent later:
research_agent in Step 5, analysis_agent in Step 7. Delete this file when both are done."""

from typing import Any

from app.graph.state import AgentState


def research_agent(state: AgentState) -> dict[str, Any]:
    return {
        "answer": "The research workflow is not built yet.",
        "found": False,
        "citations": [],
    }


def analysis_agent(state: AgentState) -> dict[str, Any]:
    return {
        "answer": "The data analysis workflow is not built yet.",
        "found": False,
        "citations": [],
    }