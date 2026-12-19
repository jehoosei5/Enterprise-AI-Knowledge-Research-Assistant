"""Placeholder so the analysis route runs end to end. It is replaced by the real analysis agent
in Step 7. Delete this file then."""

from typing import Any

from app.graph.state import AgentState


def analysis_agent(state: AgentState) -> dict[str, Any]:
    return {
        "answer": "The data analysis workflow is not built yet.",
        "found": False,
        "citations": [],
    }