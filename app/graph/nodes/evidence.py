"""The evidence validator and the query refiner: the retry loop from the design diagram."""

import logging
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel

from app.graph.nodes.rag import format_passages
from app.graph.schemas import EvidenceVerdict, RefinedQuery
from app.graph.state import AgentState

logger = logging.getLogger(__name__)

Node = Callable[[AgentState], dict[str, Any]]

VALIDATOR_PROMPT = """You check whether retrieved passages are enough to answer a question.

For each numbered passage, decide if it contains information that helps answer the question.
A passage about a related topic that does not help is NOT relevant.

Then decide sufficient: true only if the relevant passages together contain what is needed for a
correct answer. If not sufficient, write in missing what information is absent, as a short phrase
such as "a definition of X" or "how X is priced".

Be strict. Do not use your own knowledge to fill gaps."""

REFINER_PROMPT = """A search for passages to answer a question did not find enough.
Write ONE new search query likely to find the missing information.

- Use different words from the queries already tried: synonyms, official product names, or the
  specific missing detail.
- Keep it under 20 words.
- Do not answer the question."""


def make_validator(llm: BaseChatModel) -> Node:
    structured_llm = llm.with_structured_output(EvidenceVerdict)

    def validate(state: AgentState) -> dict[str, Any]:
        chunks = state["chunks"]
        result = structured_llm.invoke(
            [
                ("system", VALIDATOR_PROMPT),
                (
                    "human",
                    f"Question: {state['question']}\n\nPassages:\n{format_passages(chunks)}",
                ),
            ]
        )
        if result is None:
            # Fail open: the answer step has its own refusal rule, and a parse error should not
            # turn into a false "not found".
            logger.warning("evidence validator output could not be parsed, passing evidence on")
            return {"verdict": {"sufficient": True, "missing": "", "dropped": [], "checked": False}}

        verdict = EvidenceVerdict.model_validate(result)
        relevant = {
            g.number for g in verdict.passages if g.relevant and 1 <= g.number <= len(chunks)
        }
        kept = [chunk for number, chunk in enumerate(chunks, start=1) if number in relevant]
        dropped = [number for number in range(1, len(chunks) + 1) if number not in relevant]
        # "sufficient" with no relevant passage is a contradiction, so it counts as insufficient
        sufficient = verdict.sufficient and bool(kept)

        logger.info(
            "evidence sufficient=%s kept=%d dropped=%d", sufficient, len(kept), len(dropped)
        )
        return {
            "chunks": kept,
            "verdict": {
                "sufficient": sufficient,
                "missing": verdict.missing,
                "dropped": dropped,
                "checked": True,
            },
        }

    return validate


def make_route_after_validate(max_retries: int) -> Callable[[AgentState], str]:
    def route_after_validate(state: AgentState) -> str:
        if state["verdict"]["sufficient"]:
            return "answer"
        if state.get("retries", 0) < max_retries:
            return "query_refiner"
        return "no_evidence"

    return route_after_validate


def make_refiner(llm: BaseChatModel) -> Node:
    structured_llm = llm.with_structured_output(RefinedQuery)

    def refine(state: AgentState) -> dict[str, Any]:
        question = state["question"]
        missing = state.get("verdict", {}).get("missing", "")
        tried = state.get("tried_queries", [])
        tried_text = "\n".join(f"- {query}" for query in tried) or "- (none)"

        result = structured_llm.invoke(
            [
                ("system", REFINER_PROMPT),
                (
                    "human",
                    f"Question: {question}\nMissing information: {missing or 'unknown'}\n"
                    f"Queries already tried:\n{tried_text}",
                ),
            ]
        )
        query = RefinedQuery.model_validate(result).query.strip() if result else ""
        if not query:  # fall back to something sensible rather than failing
            query = f"{question} {missing}".strip()

        logger.info("refined query: %s", query)
        return {"search_query": query, "retries": state.get("retries", 0) + 1}

    return refine