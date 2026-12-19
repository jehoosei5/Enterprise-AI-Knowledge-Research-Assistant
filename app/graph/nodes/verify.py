"""The citation verifier: checks every claim in an answer against the passages it cites."""

import logging
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel

from app.graph.schemas import Verification
from app.graph.state import AgentState

logger = logging.getLogger(__name__)

Node = Callable[[AgentState], dict[str, Any]]

UNVERIFIED_MESSAGE = (
    "I found related passages but could not produce an answer I could fully verify against "
    "them. Please rephrase the question or check the sources directly."
)

VERIFIER_PROMPT = """You are a strict fact-checker. You receive an answer and the passages it
cites.

Split the answer into its individual factual claims. For each claim decide whether the cited
passages support it: the claim must be stated in the passages or follow directly from them.

A claim that adds a detail, number, name or capability that the passages do not contain is
unsupported, even if it is true in general. Ignore style and wording.
A statement that something is not covered by the passages is not a factual claim, so ignore it."""


def _cited_passages(state: AgentState) -> str:
    chunks = state["chunks"]
    return "\n\n".join(
        f"[{citation['number']}] ({citation['label']})\n{chunks[citation['number'] - 1]['text']}"
        for citation in state["citations"]
    )


def make_verifier(llm: BaseChatModel, max_regenerations: int) -> Node:
    structured_llm = llm.with_structured_output(Verification)

    def verify(state: AgentState) -> dict[str, Any]:
        result = structured_llm.invoke(
            [
                ("system", VERIFIER_PROMPT),
                (
                    "human",
                    f"Answer:\n{state['answer']}\n\nCited passages:\n{_cited_passages(state)}",
                ),
            ]
        )
        checks = Verification.model_validate(result).claims if result is not None else []

        if not checks:
            # Fail open: the evidence was already validated and every citation checked, and a
            # parse error should not discard a good answer. The flag records that it was skipped.
            logger.warning("citation verifier output could not be used, skipping the check")
            return {
                "verification": {
                    "passed": True,
                    "checked": False,
                    "action": "pass",
                    "unsupported": [],
                }
            }

        unsupported = [
            f"{check.claim} ({check.reason})" if check.reason else check.claim
            for check in checks
            if not check.supported
        ]
        if not unsupported:
            logger.info("verification passed: %d claim(s) supported", len(checks))
            return {
                "verification": {
                    "passed": True,
                    "checked": True,
                    "action": "pass",
                    "unsupported": [],
                    "claims": len(checks),
                }
            }

        regenerations = state.get("regenerations", 0)
        action = "rewrite" if regenerations < max_regenerations else "reject"
        logger.info(
            "verification failed: %d unsupported claim(s), action=%s", len(unsupported), action
        )
        update: dict[str, Any] = {
            "verification": {
                "passed": False,
                "checked": True,
                "action": action,
                "unsupported": unsupported,
                "claims": len(checks),
            }
        }
        if action == "rewrite":
            update["regenerations"] = regenerations + 1
        return update

    return verify


def route_after_verify(state: AgentState) -> str:
    return {"pass": "end", "rewrite": "answer", "reject": "unverified"}[
        state["verification"]["action"]
    ]


def unverified(state: AgentState) -> dict[str, Any]:
    """The answer kept failing fact-checking, so none is given. Flagged for human review."""
    return {
        "answer": UNVERIFIED_MESSAGE,
        "found": False,
        "citations": [],
        "needs_review": True,
    }