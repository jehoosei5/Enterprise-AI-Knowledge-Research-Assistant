from typing import Annotated, Any, TypedDict

RESET_HITS: dict[str, Any] = {"reset": True}


def collect_hits(current: list[dict[str, Any]] | None, update: list[dict[str, Any]]):
    """Merge the results of parallel searches. A reset marker starts a new question clean, so
    results never carry over from an earlier question on the same conversation."""
    if any(item.get("reset") for item in update):
        return [item for item in update if not item.get("reset")]
    return (current or []) + update


class AgentState(TypedDict, total=False):
    """Everything the graph passes between nodes. Plain dicts and lists only, so it can be
    saved by the Postgres checkpointer in Phase 3."""

    question: str 
    user: dict[str, Any]  

    # guardrails
    blocked: bool
    block_reason: str

    # supervisor
    route: str  
    origin: str  

    # research route
    sub_questions: list[str]
    research_hits: Annotated[list[dict[str, Any]], collect_hits] 
    # retrieval and the retry loop
    search_query: str 
    tried_queries: list[str]
    retries: int 
    chunks: list[dict[str, Any]] 
    verdict: dict[str, Any]  

    # answer
    draft: dict[str, Any]  
    answer: str
    found: bool
    citations: list[dict[str, Any]] 

    # citation verifier
    verification: dict[str, Any]  
    regenerations: int 
    needs_review: bool  

# The Phase 1 nodes were written against this name, so it stays as an alias.
RagState = AgentState