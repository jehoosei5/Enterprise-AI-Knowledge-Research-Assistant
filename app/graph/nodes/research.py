"""The research route: plan sub-questions, search for each in parallel, merge the results."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.types import Send

from app.graph.nodes.rag import document_to_chunk
from app.graph.schemas import ResearchPlan
from app.graph.state import RESET_HITS, AgentState

logger = logging.getLogger(__name__)

Node = Callable[[AgentState], dict[str, Any]]

PLANNER_PROMPT = """You plan searches over a collection of documents for a broad question.
Break the question into at most {limit} sub-questions. Each sub-question must:
- make sense on its own: name the product or topic explicitly and never use "it" or "they"
- ask for one thing that a short passage could answer, in one short sentence
- stay within what the question asks. Do not add aspects the question does not mention, such as
  pricing, limits or use cases.

Together the sub-questions must cover every part of the question. For a comparison of A and B,
ask what A is, what B is, and how they differ.

Use as few sub-questions as the question needs. Two or three is typical. Do not answer them."""


@dataclass(frozen=True)
class ResearchLimits:
    max_sub_questions: int = 3
    passages_per_sub_question: int = 4
    max_passages: int = 10  # in total, after merging, so the later model calls stay small


def clean_sub_questions(raw: list[str], question: str, limit: int) -> list[str]:
    """Tidy the planner's output: no blanks or duplicates, at most `limit`, never empty."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for text in raw:
        text = " ".join(text.split())
        if text and text.lower() not in seen:
            seen.add(text.lower())
            cleaned.append(text)
    return cleaned[:limit] or [question]


def make_planner(llm: BaseChatModel, limits: ResearchLimits) -> Node:
    structured_llm = llm.with_structured_output(ResearchPlan)

    def plan_research(state: AgentState) -> dict[str, Any]:
        result = structured_llm.invoke(
            [
                ("system", PLANNER_PROMPT.format(limit=limits.max_sub_questions)),
                ("human", state["question"]),
            ]
        )
        raw = ResearchPlan.model_validate(result).sub_questions if result is not None else []
        sub_questions = clean_sub_questions(raw, state["question"], limits.max_sub_questions)
        logger.info("research plan: %d sub-question(s)", len(sub_questions))
        return {"sub_questions": sub_questions, "research_hits": [RESET_HITS]}

    return plan_research


def fan_out(state: AgentState) -> list[Send]:
    """One search task per sub-question. LangGraph runs them in parallel."""
    return [Send("research_search", {"sub_question": text}) for text in state["sub_questions"]]


def make_research_search(retriever: BaseRetriever, limits: ResearchLimits):
    def research_search(task: dict[str, Any]) -> dict[str, Any]:
        text = task["sub_question"]
        documents = retriever.invoke(text)[: limits.passages_per_sub_question]
        return {
            "research_hits": [
                {"sub_question": text, "chunks": [document_to_chunk(doc) for doc in documents]}
            ]
        }

    return research_search


def make_join(limits: ResearchLimits) -> Node:
    """Merge the searches into one list of passages. Each sub-question gets its best passage
    first, then its second best, and so on, so one aspect cannot crowd out the others."""

    def join_research(state: AgentState) -> dict[str, Any]:
        order = {text: index for index, text in enumerate(state["sub_questions"])}
        hits = sorted(state.get("research_hits", []), key=lambda hit: order[hit["sub_question"]])
        ranked = [
            sorted(hit["chunks"], key=lambda chunk: chunk["score"] or 0, reverse=True)
            for hit in hits
        ]

        merged: list[dict[str, Any]] = []
        seen: set[Any] = set()
        for rank in range(max((len(chunks) for chunks in ranked), default=0)):
            for chunks in ranked:
                if rank < len(chunks) and chunks[rank]["chunk_id"] not in seen:
                    seen.add(chunks[rank]["chunk_id"])
                    merged.append(chunks[rank])
        merged = merged[: limits.max_passages]

        logger.info("research: %d passage(s) from %d search(es)", len(merged), len(hits))
        return {"chunks": merged, "tried_queries": list(state["sub_questions"])}

    return join_research