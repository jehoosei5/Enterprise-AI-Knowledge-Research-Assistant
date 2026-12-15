from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph

from app.graph.nodes.rag import (
    cite,
    make_answer,
    make_retrieve,
    no_evidence,
    route_after_retrieve,
)
from app.graph.state import RagState


def build_graph(retriever: BaseRetriever, llm: BaseChatModel):
    """retrieve -> (answer -> cite) or no_evidence, depending on what was found."""
    graph = StateGraph(RagState)
    graph.add_node("retrieve", make_retrieve(retriever))
    graph.add_node("answer", make_answer(llm))
    graph.add_node("cite", cite)
    graph.add_node("no_evidence", no_evidence)

    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"answer": "answer", "no_evidence": "no_evidence"},
    )
    graph.add_edge("answer", "cite")
    graph.add_edge("cite", END)
    graph.add_edge("no_evidence", END)
    return graph.compile()