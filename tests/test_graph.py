from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda

from app.graph.build import build_graph
from app.graph.nodes.rag import NOT_FOUND
from app.graph.schemas import GroundedAnswer


class FakeRetriever(BaseRetriever):
    documents: list[Document] = []

    def _get_relevant_documents(self, query, *, run_manager):
        return self.documents


class FakeLLM:
    """Stands in for a chat model that supports structured output."""

    def __init__(self, response: GroundedAnswer | None):
        self.response = response
        self.calls = 0

    def with_structured_output(self, schema):
        def respond(messages):
            self.calls += 1
            return self.response

        return RunnableLambda(respond)


def _doc(text, title, page, score=0.6):
    return Document(
        page_content=text,
        metadata={
            "chunk_id": f"id-{page}",
            "title": title,
            "page": page,
            "score": score,
            "citation": f"{title}, p. {page}",
        },
    )


DOCS = [
    _doc("Cloud9 is a cloud-based IDE.", "AWS Overview", 65),
    _doc("Fargate runs containers without servers.", "AWS Overview", 49),
]


def _run(llm, documents=DOCS):
    graph = build_graph(FakeRetriever(documents=documents), llm)
    return graph.invoke({"question": "What is Cloud9?"})


def test_supported_answer_gets_real_citations():
    llm = FakeLLM(GroundedAnswer(found=True, answer="An IDE in the cloud.", cited_passages=[1]))
    result = _run(llm)
    assert result["found"] is True
    assert result["answer"] == "An IDE in the cloud."
    assert [c["label"] for c in result["citations"]] == ["AWS Overview, p. 65"]


def test_nothing_retrieved_skips_the_model_entirely():
    llm = FakeLLM(GroundedAnswer(found=True, answer="should not be used", cited_passages=[1]))
    result = _run(llm, documents=[])
    assert result["answer"] == NOT_FOUND
    assert result["found"] is False
    assert llm.calls == 0


def test_model_saying_not_found_is_respected():
    llm = FakeLLM(GroundedAnswer(found=False, answer="", cited_passages=[]))
    result = _run(llm)
    assert result["found"] is False
    assert result["answer"] == NOT_FOUND


def test_answer_without_citations_is_rejected():
    llm = FakeLLM(GroundedAnswer(found=True, answer="Confident but unsourced.", cited_passages=[]))
    assert _run(llm)["found"] is False


def test_citations_pointing_at_missing_passages_are_dropped():
    llm = FakeLLM(GroundedAnswer(found=True, answer="Made up.", cited_passages=[7]))
    assert _run(llm)["found"] is False

    llm = FakeLLM(GroundedAnswer(found=True, answer="Mixed.", cited_passages=[2, 7, 2]))
    result = _run(llm)
    assert [c["number"] for c in result["citations"]] == [2]


def test_unparseable_model_output_is_treated_as_not_found():
    assert _run(FakeLLM(None))["found"] is False