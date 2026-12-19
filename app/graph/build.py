import logging
import time
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph

from app.graph.nodes.evidence import make_refiner, make_route_after_validate, make_validator
from app.graph.nodes.guardrails import make_guardrails, route_after_guardrails
from app.graph.nodes.rag import (
    cite,
    make_answer,
    make_retrieve,
    no_evidence,
    route_after_cite,
    route_after_retrieve,
)
from app.graph.nodes.research import (
    ResearchLimits,
    fan_out,
    make_join,
    make_planner,
    make_research_search,
)
from app.graph.nodes.respond import decline
from app.graph.nodes.stubs import analysis_agent
from app.graph.nodes.supervisor import make_supervisor, route_after_supervisor
from app.graph.nodes.verify import make_verifier, route_after_verify, unverified
from app.graph.state import AgentState

logger = logging.getLogger(__name__)


def _timed(name: str, node: Callable[[Any], dict[str, Any]]):
    """Log how long each node takes, so slow steps (and slow model calls) are easy to spot."""

    def run(state):
        started = time.perf_counter()
        try:
            return node(state)
        finally:
            logger.info("%s took %.1fs", name, time.perf_counter() - started)

    return run


def build_graph(
    retriever: BaseRetriever,
    llm: BaseChatModel,
    max_question_chars: int = 2000,
    max_retries: int = 2,
    max_regenerations: int = 2,
    fast_llm: BaseChatModel | None = None,
    research: ResearchLimits | None = None,
):
    """
    START -> guardrails -> supervisor -> one of:
        rag:          retrieve -> validate -> answer -> cite -> verify -> END
                                     |                             |  unsupported claims:
                                     |                             |  answer again (limited), or
                                     |                             |  unverified
                                     |  insufficient: query_refiner -> supervisor -> retrieve ...
                                     |  out of retries, or nothing found: no_evidence
        research:     plan_research -> research_search (one per sub-question, in parallel)
                      -> join_research -> validate -> answer -> cite -> verify (as above)
        analysis:     analysis_agent   (placeholder)
        out_of_scope: decline
    Blocked input goes from guardrails straight to decline.

    `fast_llm` (optional) is a smaller model used for the cheap steps: routing, evidence checks
    and query rewriting. Answering and fact-checking always use `llm`.
    """
    graph = StateGraph(AgentState)
    fast = fast_llm or llm
    limits = research or ResearchLimits()

    def add(name: str, node: Callable[[Any], dict[str, Any]]) -> None:
        graph.add_node(name, _timed(name, node))

    add("guardrails", make_guardrails(max_question_chars))
    add("supervisor", make_supervisor(fast))
    add("decline", decline)
    add("retrieve", make_retrieve(retriever))
    add("validate", make_validator(fast))
    add("query_refiner", make_refiner(fast))
    add("answer", make_answer(llm))
    add("cite", cite)
    add("verify", make_verifier(llm, max_regenerations))
    add("unverified", unverified)
    add("no_evidence", no_evidence)
    add("plan_research", make_planner(llm, limits))
    add("research_search", make_research_search(retriever, limits))
    add("join_research", make_join(limits))
    add("analysis_agent", analysis_agent)

    graph.add_edge(START, "guardrails")
    graph.add_conditional_edges(
        "guardrails",
        route_after_guardrails,
        {"supervisor": "supervisor", "decline": "decline"},
    )
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "retrieve": "retrieve",
            "plan_research": "plan_research",
            "analysis_agent": "analysis_agent",
            "decline": "decline",
        },
    )
    graph.add_conditional_edges("plan_research", fan_out, ["research_search"])
    graph.add_edge("research_search", "join_research")
    for source in ("retrieve", "join_research"):
        graph.add_conditional_edges(
            source,
            route_after_retrieve,
            {"validate": "validate", "no_evidence": "no_evidence"},
        )
    graph.add_conditional_edges(
        "validate",
        make_route_after_validate(max_retries),
        {"answer": "answer", "query_refiner": "query_refiner", "no_evidence": "no_evidence"},
    )
    graph.add_edge("query_refiner", "supervisor")
    graph.add_edge("answer", "cite")
    graph.add_conditional_edges("cite", route_after_cite, {"verify": "verify", "end": END})
    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {"end": END, "answer": "answer", "unverified": "unverified"},
    )
    for terminal in ("unverified", "no_evidence", "decline", "analysis_agent"):
        graph.add_edge(terminal, END)

    # Each evidence retry adds about four steps, each answer rewrite about three
    limit = 20 + 5 * max_retries + 4 * max_regenerations
    return graph.compile().with_config(recursion_limit=limit)