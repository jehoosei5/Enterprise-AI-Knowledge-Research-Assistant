from typing import Literal

from pydantic import BaseModel, Field


class GroundedAnswer(BaseModel):
    """What the model must return: an answer, whether it was found, and which passages it used."""

    found: bool = Field(description="True only if the passages contain the answer to the question.")
    answer: str = Field(description="The answer, using only the passages. Empty if not found.")
    cited_passages: list[int] = Field(
        default_factory=list,
        description="Numbers of the passages the answer is based on, for example [1, 3].",
    )


class RouteDecision(BaseModel):
    """The supervisor's choice of which agent should handle a message."""

    route: Literal["rag", "research", "analysis", "out_of_scope"]
    reason: str = Field(description="One short sentence explaining the choice.")

class PassageGrade(BaseModel):
    number: int = Field(description="The passage number, as shown in the prompt.")
    relevant: bool = Field(
        description="True if the passage contains information that helps answer the question."
    )


class EvidenceVerdict(BaseModel):
    """The evidence validator's judgement of the retrieved passages."""

    passages: list[PassageGrade]
    sufficient: bool = Field(
        description="True only if the relevant passages together contain what is needed to answer."
    )
    missing: str = Field(
        default="",
        description="If not sufficient: the information that is missing, as a short phrase.",
    )


class RefinedQuery(BaseModel):
    query: str = Field(description="A new search query of fewer than 20 words.")

class ClaimCheck(BaseModel):
    claim: str = Field(description="One factual claim taken from the answer.")
    supported: bool = Field(
        description="True only if the cited passages state this claim or it follows directly."
    )
    reason: str = Field(default="", description="If unsupported: what is wrong, briefly.")


class Verification(BaseModel):
    """The citation verifier's claim-by-claim check of an answer."""

    claims: list[ClaimCheck]


class ResearchPlan(BaseModel):
    """The research planner's breakdown of a broad question into searchable sub-questions."""

    sub_questions: list[str] = Field(
        description="Self-contained questions that together cover every part of the question."
    )