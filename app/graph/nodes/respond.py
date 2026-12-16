"""Nodes that end the run without answering from documents."""

from typing import Any

from app.graph.state import AgentState

OUT_OF_SCOPE_MESSAGE = (
    "I answer questions about the documents in the knowledge base. "
    "Ask me something about their content."
)


def decline(state: AgentState) -> dict[str, Any]:
    """Used for blocked input and for messages that are not questions about documents."""
    message = state.get("block_reason") if state.get("blocked") else OUT_OF_SCOPE_MESSAGE
    return {"answer": message or OUT_OF_SCOPE_MESSAGE, "found": False, "citations": []}