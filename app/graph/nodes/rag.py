"""Nodes for the RAG route: retrieve, answer, cite."""

from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever

from app.graph.schemas import GroundedAnswer
from app.graph.state import AgentState

NOT_FOUND = "I could not find this in the documents."

SYSTEM_PROMPT = """You answer questions using ONLY the numbered passages provided.

Rules:
- If the passages do not contain the answer, set found to false and leave answer empty.
  Do this even if you know the answer from your own knowledge.
- A passage that is merely about a related topic does not count. It must actually answer the
  question.
- Put the numbers of the passages you used in cited_passages.
- Answer in one or two complete sentences.
- Be concise and do not add facts that are not in the passages."""

RESEARCH_PROMPT = """You write a short report that answers a question using ONLY the numbered
passages provided.

Rules:
- If the passages do not contain enough to answer, set found to false and leave answer empty.
  Do this even if you know the answer from your own knowledge.
- State only what the passages say. Do not add your own conclusions or inferences.
- Cover every part of the question that the passages support. If a part of the question is not
  covered by the passages, say which part is missing instead of guessing.
- When the question compares things, describe each one from the passages. Add a contrast only
  if a passage states it directly. Otherwise say "The passages do not compare them directly."
  Never write your own comparison or summary.
- Write 3 to 6 sentences, or a short bullet list when comparing things. Put the passage number
  in square brackets after each statement, like [2].
- Put the numbers of all passages you used in cited_passages.
- Do not add facts that are not in the passages."""

Node = Callable[[AgentState], dict[str, Any]]


def document_to_chunk(doc: Document) -> dict[str, Any]:
    """The plain-dict form of a retrieved passage that is kept in the graph state."""
    return {
        "chunk_id": doc.metadata.get("chunk_id"),
        "text": doc.page_content,
        "title": doc.metadata.get("title"),
        "page": doc.metadata.get("page"),
        "score": doc.metadata.get("score"),
        "citation": doc.metadata.get("citation"),
    }


def make_retrieve(retriever: BaseRetriever) -> Node:
    def retrieve(state: AgentState) -> dict[str, Any]:
        # On a retry the rewritten query is used. The user's own question is never changed.
        query = state.get("search_query") or state["question"]
        documents = retriever.invoke(query)
        found = [document_to_chunk(doc) for doc in documents]

        # Evidence builds up: passages the validator already accepted are kept on a retry.
        kept = state.get("chunks", []) if state.get("retries", 0) > 0 else []
        seen = {chunk["chunk_id"] for chunk in kept}
        merged = kept + [chunk for chunk in found if chunk["chunk_id"] not in seen]
        return {"chunks": merged, "tried_queries": [*state.get("tried_queries", []), query]}

    return retrieve


def format_passages(chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{number}] ({chunk['citation']})\n{chunk['text']}"
        for number, chunk in enumerate(chunks, start=1)
    )


def make_answer(llm: BaseChatModel) -> Node:
    structured_llm = llm.with_structured_output(GroundedAnswer)

    def answer(state: AgentState) -> dict[str, Any]:
        human = f"Question: {state['question']}\n\nPassages:\n{format_passages(state['chunks'])}"

        # When the verifier rejected an earlier draft, tell the model exactly what was wrong
        unsupported = state.get("verification", {}).get("unsupported", [])
        if unsupported:
            human += (
                "\n\nYour previous answer contained claims the passages do not support:\n"
                + "\n".join(f"- {claim}" for claim in unsupported)
                + "\nRewrite the answer without these claims. Do not replace them with new "
                    "conclusions, comparisons or summaries. A shorter answer is fine."
            )

        system = RESEARCH_PROMPT if state.get("route") == "research" else SYSTEM_PROMPT
        result = structured_llm.invoke([("system", system), ("human", human)])
        if result is None:  # the model returned something we could not parse
            return {"draft": {"found": False, "answer": "", "cited_passages": []}}
        return {"draft": GroundedAnswer.model_validate(result).model_dump()}

    return answer


def no_evidence(state: AgentState) -> dict[str, Any]:
    """Nothing relevant was found, even after rewriting the query."""
    return {"answer": NOT_FOUND, "found": False, "citations": []}


def cite(state: AgentState) -> dict[str, Any]:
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


def route_after_retrieve(state: AgentState) -> str:
    return "validate" if state["chunks"] else "no_evidence"


def route_after_cite(state: AgentState) -> str:
    """Only answers that survived citation checking need fact-checking."""
    return "verify" if state["found"] else "end"