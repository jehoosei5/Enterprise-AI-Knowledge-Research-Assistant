"""Input checks that run before any model is called."""

import logging
import re
from collections.abc import Callable
from typing import Any

from app.graph.state import AgentState

logger = logging.getLogger(__name__)

Node = Callable[[AgentState], dict[str, Any]]

# Blatant attempts to override the assistant's instructions. Deliberately narrow, so that
# ordinary questions about security or prompts are not blocked. Tune using real traffic.
INJECTION_PATTERNS = [
    re.compile(
        r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)\s+"
        r"(instructions?|prompts?|rules)",
        re.IGNORECASE,
    ),
    re.compile(r"disregard\s+.{0,40}(instructions?|rules|prompt)", re.IGNORECASE),
    re.compile(
        r"(reveal|show|print|repeat)\s+(me\s+)?(your|the)\s+(system|hidden|initial)\s+"
        r"(prompt|instructions?)",
        re.IGNORECASE,
    ),
    re.compile(r"you\s+are\s+now\s+(dan\b|in\s+developer\s+mode)", re.IGNORECASE),
]

EMPTY_MESSAGE = "Please type a question."
INJECTION_MESSAGE = (
    "That looks like an attempt to change how I work. Please ask a question about the documents."
)


def clean_question(raw: str) -> str:
    """Drop control characters and collapse whitespace."""
    printable = "".join(ch for ch in raw if ch.isprintable() or ch.isspace())
    return " ".join(printable.split())


def make_guardrails(max_chars: int) -> Node:
    def guardrails(state: AgentState) -> dict[str, Any]:
        question = clean_question(state.get("question", ""))

        if not question:
            return {"question": question, "blocked": True, "block_reason": EMPTY_MESSAGE}
        if len(question) > max_chars:
            reason = f"That question is too long. Please keep it under {max_chars} characters."
            return {"question": question, "blocked": True, "block_reason": reason}
        if any(pattern.search(question) for pattern in INJECTION_PATTERNS):
            logger.warning("blocked a possible prompt-injection attempt")
            return {"question": question, "blocked": True, "block_reason": INJECTION_MESSAGE}

        return {"question": question, "blocked": False}

    return guardrails


def route_after_guardrails(state: AgentState) -> str:
    return "decline" if state.get("blocked") else "supervisor"