from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """Everything the graph passes between nodes. Plain dicts and lists only, so it can be
    saved by the Postgres checkpointer in Phase 3."""

    question: str 
    user: dict[str, Any] 
    blocked: bool
    block_reason: str

    # supervisor
    route: str  
    origin: str 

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

RagState = AgentState