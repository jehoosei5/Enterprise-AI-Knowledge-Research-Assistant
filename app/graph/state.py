from typing import Any, TypedDict


class RagState(TypedDict, total=False):
    """Everything the graph passes between nodes. Plain dicts and lists only, so it can be
    saved by the Postgres checkpointer in Phase 3."""

    question: str
    chunks: list[dict[str, Any]]  # retrieved passages: text, title, page, score, citation
    draft: dict[str, Any]  # the model's raw structured answer
    answer: str
    found: bool
    citations: list[dict[str, Any]]  # passages actually used: number, label, score