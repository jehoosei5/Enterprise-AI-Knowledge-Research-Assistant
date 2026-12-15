from pydantic import BaseModel, Field


class GroundedAnswer(BaseModel):
    """What the model must return: an answer, whether it was found, and which passages it used."""

    found: bool = Field(description="True only if the passages contain the answer to the question.")
    answer: str = Field(description="The answer, using only the passages. Empty if not found.")
    cited_passages: list[int] = Field(
        default_factory=list,
        description="Numbers of the passages the answer is based on, for example [1, 3].",
    )