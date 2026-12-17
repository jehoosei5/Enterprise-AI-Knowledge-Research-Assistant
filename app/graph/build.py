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
from app.graph.nodes.respond import decline
from app.graph.nodes.stubs import analysis_agent, research_agent
from app.graph.nodes.supervisor import make_supervisor, route_after_supervisor
from app.graph.nodes.verify import make_verifier, route_after_verify, unverified
from app.graph.state import AgentState


def build_graph(
    retriever: BaseRetriever,
    llm: BaseChatModel,
    max_question_chars: int = 2000,
    max_retries: int = 2,
    max_regenerations: int = 2,
):
    """
    START -> guardrails -> supervisor -> one of:
        rag:          retrieve -> validate -> answer -> cite -> verify -> END
                                     |                             |  unsupported claims:
                                     |                             |  answer again (limited), or
                                     |                             |  unverified
                                     |  insufficient: query_refiner -> supervisor -> retrieve ...
                                     |  out of retries, or nothing found: no_evidence
        research:     research_agent   (placeholder)
        analysis:     analysis_agent   (placeholder)
        out_of_scope: decline
    Blocked input goes from guardrails straight to decline.
    """
    graph = StateGraph(AgentState)

    graph.add_node("guardrails", make_guardrails(max_question_chars))
    graph.add_node("supervisor", make_supervisor(llm))
    graph.add_node("decline", decline)
    graph.add_node("retrieve", make_retrieve(retriever))
    graph.add_node("validate", make_validator(llm))
    graph.add_node("query_refiner", make_refiner(llm))
    graph.add_node("answer", make_answer(llm))
    graph.add_node("cite", cite)
    graph.add_node("verify", make_verifier(llm, max_regenerations))
    graph.add_node("unverified", unverified)
    graph.add_node("no_evidence", no_evidence)
    graph.add_node("research_agent", research_agent)
    graph.add_node("analysis_agent", analysis_agent)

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
            "research_agent": "research_agent",
            "analysis_agent": "analysis_agent",
            "decline": "decline",
        },
    )
    graph.add_conditional_edges(
        "retrieve",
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
    for terminal in ("unverified", "no_evidence", "decline", "research_agent", "analysis_agent"):
        graph.add_edge(terminal, END)

    # Each evidence retry adds about four steps, each answer rewrite about three
    limit = 20 + 5 * max_retries + 4 * max_regenerations
    return graph.compile().with_config(recursion_limit=limit)