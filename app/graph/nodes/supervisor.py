"""The supervisor decides which agent handles a request."""

import logging
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel

from app.graph.schemas import RouteDecision
from app.graph.state import AgentState

logger = logging.getLogger(__name__)

Node = Callable[[AgentState], dict[str, Any]]

AGENT_ROUTES = {"rag", "research", "analysis"}
DEFAULT_ROUTE = "rag"  # used when the model's answer cannot be parsed

SUPERVISOR_PROMPT = """You route messages for an assistant that answers questions from a
collection of documents. Choose exactly one route.

- rag: a specific question that one or two passages could answer: a definition, a fact, a
  how-to, or "what does X do".
  Examples: "What is AWS Cloud9?", "Which instances are built for inference?"
- research: a broad or multi-part question that needs several searches and a synthesis:
  comparisons, "summarise everything about...", pros and cons, or several topics combined.
  Examples: "Compare ECS and EKS", "Summarise the security services and how they relate"
- analysis: a question about numbers in an uploaded data file: totals, averages, trends,
  counts, rankings.
  Examples: "What was the average order value last quarter?", "How many rows have errors?"
- out_of_scope: not a request for information from documents: greetings, thanks, small talk,
  requests to write code or creative text, or requests to take an action.
  Examples: "Hello", "Thanks!", "Write me a poem", "Delete my account"

Do NOT judge whether the documents contain the answer. That is checked later. A question on any
subject, even one the documents may not cover, is rag or research."""


def make_supervisor(llm: BaseChatModel) -> Node:
    structured_llm = llm.with_structured_output(RouteDecision)

    def supervisor(state: AgentState) -> dict[str, Any]:
        # A retry goes back to the agent that produced the weak evidence, without re-classifying.
        origin = state.get("origin")
        if origin in AGENT_ROUTES and state.get("retries", 0) > 0:
            return {"route": origin}

        decision = structured_llm.invoke(
            [("system", SUPERVISOR_PROMPT), ("human", state["question"])]
        )
        if decision is None:
            logger.warning("supervisor output could not be parsed, using %s", DEFAULT_ROUTE)
            route = DEFAULT_ROUTE
        else:
            route = RouteDecision.model_validate(decision).route
            logger.info("route=%s", route)

        return {"route": route, "origin": route if route in AGENT_ROUTES else ""}

    return supervisor


def route_after_supervisor(state: AgentState) -> str:
    """Name of the next node for each route."""
    route = state["route"]
    if route in ("rag", "research") and state.get("retries", 0) > 0:
        # A retry is always one refined search, merged with the passages already accepted
        return "retrieve"
    return {
        "rag": "retrieve",
        "research": "plan_research",
        "analysis": "analysis_agent",
    }.get(route, "decline")