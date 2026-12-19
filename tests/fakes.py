"""Fake retriever and fake chat model shared by the graph tests."""

import re

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from app.graph.schemas import (
    ClaimCheck,
    EvidenceVerdict,
    GroundedAnswer,
    PassageGrade,
    RefinedQuery,
    ResearchPlan,
    RouteDecision,
    Verification,
)


class FakeRetriever(BaseRetriever):
    """Returns `documents` every time, or one entry of `batches` per call (the last repeats).
    `by_query` gives specific queries their own results."""

    documents: list[Document] = []
    batches: list[list[Document]] = Field(default_factory=list)
    by_query: dict[str, list[Document]] = Field(default_factory=dict)
    queries: list[str] = Field(default_factory=list)

    def _get_relevant_documents(self, query, *, run_manager):
        self.queries.append(query)
        if query in self.by_query:
            return self.by_query[query]
        if self.batches:
            return self.batches[min(len(self.queries) - 1, len(self.batches) - 1)]
        return self.documents


def verdict(grades: dict[int, bool], sufficient: bool, missing: str = "") -> EvidenceVerdict:
    return EvidenceVerdict(
        passages=[PassageGrade(number=n, relevant=r) for n, r in grades.items()],
        sufficient=sufficient,
        missing=missing,
    )


class FakeLLM:
    """Stands in for a chat model that supports structured output.

    route:         the supervisor's choice, or None to simulate an unparseable answer
    response:      the grounded answer (None simulates an unparseable answer)
    responses:     grounded answers, one per answer call (the last repeats). Overrides `response`.
    verdicts:      evidence verdicts, one per validation (the last repeats). None means "every
                   passage is relevant and the evidence is sufficient".
    refined:       rewritten queries, one per refinement (the last repeats). None or [] simulates
                   an unparseable answer.
    plan:          the research planner's sub-questions, or None to simulate an unparseable answer
    verifications: fact-check results, one per check (the last repeats). None means "every claim
                   is supported". A list containing None simulates an unusable verifier answer.
    """

    def __init__(
        self,
        response: GroundedAnswer | None = None,
        route: str | None = "rag",
        verdicts: list[EvidenceVerdict] | None = None,
        refined: list[str] | None = None,
        responses: list[GroundedAnswer] | None = None,
        verifications: list[Verification | None] | None = None,
        plan: list[str] | None = None,
    ):
        self.response = response
        self.route = route
        self.verdicts = verdicts
        self.refined = refined
        self.responses = responses
        self.verifications = verifications
        self.plan = plan
        self.plan_calls = 0
        self.answer_systems: list[str] = []
        self.answer_prompts: list[str] = []
        self.verify_prompts: list[str] = []
        self.verify_calls = 0
        self.calls = 0  # answer calls
        self.route_calls = 0
        self.validate_calls = 0
        self.refine_calls = 0

    def with_structured_output(self, schema):
        def respond(messages):
            if schema is RouteDecision:
                self.route_calls += 1
                return None if self.route is None else RouteDecision(route=self.route, reason="t")

            if schema is EvidenceVerdict:
                self.validate_calls += 1
                if self.verdicts is None:
                    numbers = [int(n) for n in re.findall(r"^\[(\d+)\]", messages[1][1], re.M)]
                    return verdict({n: True for n in numbers}, sufficient=True)
                return self.verdicts[min(self.validate_calls - 1, len(self.verdicts) - 1)]

            if schema is RefinedQuery:
                self.refine_calls += 1
                if not self.refined:
                    return None
                index = min(self.refine_calls - 1, len(self.refined) - 1)
                return RefinedQuery(query=self.refined[index])

            if schema is ResearchPlan:
                self.plan_calls += 1
                return None if self.plan is None else ResearchPlan(sub_questions=self.plan)

            if schema is Verification:
                self.verify_calls += 1
                self.verify_prompts.append(messages[1][1])
                if self.verifications is None:
                    return checks(("the answer", True))
                return self.verifications[min(self.verify_calls - 1, len(self.verifications) - 1)]

            self.calls += 1
            self.answer_systems.append(messages[0][1])
            self.answer_prompts.append(messages[1][1])
            if self.responses:
                return self.responses[min(self.calls - 1, len(self.responses) - 1)]
            return self.response

        return RunnableLambda(respond)


def checks(*claims: tuple[str, bool], reason: str = "") -> Verification:
    """Build a verification result: checks(("claim one", True), ("claim two", False))."""
    return Verification(
        claims=[
            ClaimCheck(claim=text, supported=ok, reason="" if ok else reason) for text, ok in claims
        ]
    )


def make_doc(text, title, page, score=0.6, chunk_id=None):
    return Document(
        page_content=text,
        metadata={
            "chunk_id": chunk_id or f"id-{page}",
            "title": title,
            "page": page,
            "score": score,
            "citation": f"{title}, p. {page}",
        },
    )