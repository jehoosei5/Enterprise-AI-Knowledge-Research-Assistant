"""Nodes for the basic RAG graph: retrieve, answer, cite."""

from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever

from app.graph.schemas import GroundedAnswer
from app.graph.state import RagState

NOT_FOUND = "I could not find this in the documents."

SYSTEM_PROMPT = """You answer questions using ONLY the numbered passages provided.

Rules:
- If the passages do not contain the answer, set found to false and leave answer empty.
  Do this even if you know the answer from your own knowledge.
- A passage that is merely about a related topic does not count. It must actually answer the
  question.
- Put the numbers of the passages you used in cited_passages.
- Be concise and do not add facts that are not in the passages."""

Node = Callable[[RagState], dict[str, Any]]


def make_retrieve(retriever: BaseRetriever) -> Node:
    def retrieve(state: RagState) -> dict[str, Any]:
        documents = retriever.invoke(state["question"])
        chunks = [
            {
                "chunk_id": doc.metadata.get("chunk_id"),
                "text": doc.page_content,
                "title": doc.metadata.get("title"),
                "page": doc.metadata.get("page"),
                "score": doc.metadata.get("score"),
                "citation": doc.metadata.get("citation"),
            }
            for doc in documents
        ]
        return {"chunks": chunks}

    return retrieve


def _format_passages(chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{number}] ({chunk['citation']})\n{chunk['text']}"
        for number, chunk in enumerate(chunks, start=1)
    )


def make_answer(llm: BaseChatModel) -> Node:
    structured_llm = llm.with_structured_output(GroundedAnswer)

    def answer(state: RagState) -> dict[str, Any]:
        messages = [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                f"Question: {state['question']}\n\nPassages:\n{_format_passages(state['chunks'])}",
            ),
        ]
        result = structured_llm.invoke(messages)
        if result is None:  # the model returned something we could not parse
            return {"draft": {"found": False, "answer": "", "cited_passages": []}}
        return {"draft": GroundedAnswer.model_validate(result).model_dump()}

    return answer


def no_evidence(state: RagState) -> dict[str, Any]:
    """Nothing relevant was retrieved, so we skip the model call entirely."""
    return {"answer": NOT_FOUND, "found": False, "citations": []}


def cite(state: RagState) -> dict[str, Any]:
    """Keep only citations that point at real passages. An answer with none is not accepted."""
    draft = state["draft"]
    chunks = state["chunks"]
    numbers = sorted({n for n in draft["cited_passages"] if 1 <= n <= len(chunks)})

    if not draft["found"] or not numbers or not draft["answer"].strip():
        return {"answer": NOT_FOUND, "found": False, "citations": []}

    citations = [
        {
            "number": n,
            "label": chunks[n - 1]["citation"],
            "chunk_id": chunks[n - 1]["chunk_id"],
            "score": chunks[n - 1]["score"],
        }
        for n in numbers
    ]
    return {"answer": draft["answer"].strip(), "found": True, "citations": citations}


def route_after_retrieve(state: RagState) -> str:
    return "answer" if state["chunks"] else "no_evidence"