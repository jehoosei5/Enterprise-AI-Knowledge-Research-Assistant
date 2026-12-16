from langchain_core.runnables import RunnableLambda

from app.graph.build import build_graph
from app.graph.nodes.rag import NOT_FOUND
from app.graph.schemas import GroundedAnswer
from tests.fakes import FakeLLM, FakeRetriever, make_doc, verdict

QUESTION = "What is Cloud9?"
GOOD = GroundedAnswer(found=True, answer="An IDE in the cloud.", cited_passages=[1])

CLOUD9 = make_doc("Cloud9 is a cloud-based IDE.", "AWS Overview", 65, chunk_id="c9")
FARGATE = make_doc("Fargate runs containers.", "AWS Overview", 49, chunk_id="fg")
LAMBDA = make_doc("Lambda runs code without servers.", "AWS Overview", 50, chunk_id="lm")

INSUFFICIENT = verdict({1: False}, sufficient=False, missing="a definition of Cloud9")


def _run(llm, retriever, **build_kwargs):
    graph = build_graph(retriever, llm, **build_kwargs)
    return graph.invoke({"question": QUESTION})


def test_irrelevant_passages_are_dropped_before_answering():
    retriever = FakeRetriever(documents=[FARGATE, CLOUD9])
    llm = FakeLLM(GOOD, verdicts=[verdict({1: False, 2: True}, sufficient=True)])
    result = _run(llm, retriever)
    assert [c["chunk_id"] for c in result["chunks"]] == ["c9"]
    assert [c["label"] for c in result["citations"]] == ["AWS Overview, p. 65"]
    assert result["verdict"]["dropped"] == [1]
    assert llm.refine_calls == 0


def test_insufficient_evidence_triggers_a_rewrite_and_a_second_search():
    retriever = FakeRetriever(batches=[[FARGATE], [CLOUD9]])
    llm = FakeLLM(
        GOOD,
        verdicts=[INSUFFICIENT, verdict({1: True}, sufficient=True)],
        refined=["AWS Cloud9 integrated development environment"],
    )
    result = _run(llm, retriever)

    assert retriever.queries == [QUESTION, "AWS Cloud9 integrated development environment"]
    assert result["question"] == QUESTION  # the user's question is never rewritten
    assert result["retries"] == 1
    assert result["found"] is True
    assert llm.route_calls == 1  # the retry did not re-classify
    assert llm.refine_calls == 1


def test_gives_up_after_the_retry_limit():
    retriever = FakeRetriever(documents=[FARGATE])
    llm = FakeLLM(GOOD, verdicts=[INSUFFICIENT], refined=["first rewrite", "second rewrite"])
    result = _run(llm, retriever)

    assert retriever.queries == [QUESTION, "first rewrite", "second rewrite"]
    assert result["retries"] == 2
    assert result["answer"] == NOT_FOUND
    assert result["found"] is False
    assert llm.calls == 0  # the answer model was never asked
    assert llm.refine_calls == 2


def test_zero_retries_means_no_rewriting():
    retriever = FakeRetriever(documents=[FARGATE])
    llm = FakeLLM(GOOD, verdicts=[INSUFFICIENT], refined=["unused"])
    result = _run(llm, retriever, max_retries=0)
    assert result["found"] is False
    assert llm.refine_calls == 0
    assert retriever.queries == [QUESTION]


def test_accepted_passages_are_kept_across_retries():
    retriever = FakeRetriever(batches=[[CLOUD9], [LAMBDA]])
    llm = FakeLLM(
        GOOD,
        verdicts=[
            verdict({1: True}, sufficient=False, missing="how it is priced"),
            verdict({1: True, 2: True}, sufficient=True),
        ],
        refined=["Cloud9 pricing"],
    )
    result = _run(llm, retriever)
    assert [c["chunk_id"] for c in result["chunks"]] == ["c9", "lm"]


def test_sufficient_with_no_relevant_passages_is_not_sufficient():
    retriever = FakeRetriever(documents=[FARGATE])
    llm = FakeLLM(GOOD, verdicts=[verdict({1: False}, sufficient=True)], refined=["x"])
    result = _run(llm, retriever, max_retries=0)
    assert result["found"] is False
    assert result["verdict"]["sufficient"] is False


def test_unparseable_validator_output_passes_evidence_on():
    class BrokenValidatorLLM(FakeLLM):
        def with_structured_output(self, schema):
            if schema.__name__ == "EvidenceVerdict":
                return RunnableLambda(lambda messages: None)
            return super().with_structured_output(schema)

    retriever = FakeRetriever(documents=[CLOUD9])
    result = _run(BrokenValidatorLLM(GOOD), retriever)
    assert result["found"] is True
    assert result["verdict"]["checked"] is False


def test_refiner_failure_falls_back_to_question_plus_missing_text():
    retriever = FakeRetriever(batches=[[FARGATE], [CLOUD9]])
    llm = FakeLLM(
        GOOD,
        verdicts=[INSUFFICIENT, verdict({1: True}, sufficient=True)],
        refined=None,  # the refiner returns nothing usable
    )
    result = _run(llm, retriever)
    assert retriever.queries[1] == f"{QUESTION} a definition of Cloud9"
    assert result["found"] is True