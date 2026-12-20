from app.graph.build import build_graph
from app.graph.nodes.rag import NOT_FOUND
from app.graph.nodes.verify import UNVERIFIED_MESSAGE
from app.graph.schemas import GroundedAnswer
from tests.fakes import FakeLLM, FakeRetriever, checks, make_doc

QUESTION = "What is Cloud9?"
CLOUD9 = make_doc("Cloud9 is a cloud-based IDE.", "AWS Overview", 65, chunk_id="c9")
FARGATE = make_doc("Fargate runs containers.", "AWS Overview", 49, chunk_id="fg")

GOOD = GroundedAnswer(found=True, answer="Cloud9 is an IDE.", cited_passages=[1])
EMBELLISHED = GroundedAnswer(
    found=True, answer="Cloud9 is an IDE and it is free forever.", cited_passages=[1]
)

BAD_CHECK = checks(("Cloud9 is an IDE", True), ("it is free forever", False), reason="not stated")
GOOD_CHECK = checks(("Cloud9 is an IDE", True))


def _run(llm, documents=(CLOUD9, FARGATE), **build_kwargs):
    graph = build_graph(FakeRetriever(documents=list(documents)), llm, **build_kwargs)
    return graph.invoke({"question": QUESTION})


def test_fully_supported_answer_passes_on_the_first_check():
    llm = FakeLLM(GOOD, verifications=[GOOD_CHECK])
    result = _run(llm)
    assert result["found"] is True
    assert result["answer"] == "Cloud9 is an IDE."
    assert result["verification"]["passed"] is True
    assert result["verification"]["checked"] is True
    assert llm.verify_calls == 1
    assert llm.calls == 1


def test_unsupported_claim_triggers_a_rewrite_with_feedback():
    llm = FakeLLM(
        responses=[EMBELLISHED, GOOD],
        verifications=[BAD_CHECK, GOOD_CHECK],
    )
    result = _run(llm)

    assert llm.calls == 2
    assert llm.verify_calls == 2
    assert "it is free forever (not stated)" in llm.answer_prompts[1]
    assert "Do not replace them" in llm.answer_prompts[1]
    assert "it is free forever" not in llm.answer_prompts[0]
    assert result["answer"] == "Cloud9 is an IDE."
    assert result["found"] is True
    assert result["regenerations"] == 1


def test_gives_up_after_the_rewrite_limit_and_flags_review():
    llm = FakeLLM(EMBELLISHED, verifications=[BAD_CHECK])
    result = _run(llm)

    assert llm.calls == 3  # the first draft and two rewrites
    assert llm.verify_calls == 3
    assert result["answer"] == UNVERIFIED_MESSAGE
    assert result["found"] is False
    assert result["citations"] == []
    assert result["needs_review"] is True
    assert result["regenerations"] == 2


def test_zero_rewrites_rejects_at_the_first_failure():
    llm = FakeLLM(EMBELLISHED, verifications=[BAD_CHECK])
    result = _run(llm, max_regenerations=0)
    assert llm.calls == 1
    assert result["answer"] == UNVERIFIED_MESSAGE


def test_unusable_verifier_output_lets_the_answer_through_but_is_recorded():
    for broken in ([None], [checks()]):  # unparseable, and no claims found
        llm = FakeLLM(GOOD, verifications=broken)
        result = _run(llm)
        assert result["found"] is True
        assert result["verification"]["checked"] is False


def test_answers_that_were_not_found_skip_the_verifier():
    llm = FakeLLM(GroundedAnswer(found=False, answer="", cited_passages=[]))
    result = _run(llm)
    assert result["answer"] == NOT_FOUND
    assert llm.verify_calls == 0


def test_verifier_only_sees_the_passages_the_answer_cites():
    llm = FakeLLM(GOOD, verifications=[GOOD_CHECK])  # cites passage 1 only
    _run(llm, documents=(CLOUD9, FARGATE))
    prompt = llm.verify_prompts[0]
    assert "Cloud9 is a cloud-based IDE." in prompt
    assert "Fargate runs containers." not in prompt
    assert "Cloud9 is an IDE." in prompt  # the answer itself is included