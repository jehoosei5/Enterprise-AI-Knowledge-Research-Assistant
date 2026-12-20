from app.graph.build import build_graph
from app.graph.nodes.rag import NOT_FOUND
from app.graph.nodes.research import ResearchLimits, clean_sub_questions
from app.graph.schemas import GroundedAnswer
from app.graph.state import RESET_HITS, collect_hits
from tests.fakes import FakeLLM, FakeRetriever, checks, make_doc, verdict

QUESTION = "Compare ECS and EKS"
ECS_Q = "What is Amazon ECS?"
EKS_Q = "What is Amazon EKS?"
DIFF_Q = "How do ECS and EKS differ?"

ECS = make_doc("ECS runs containers.", "AWS Overview", 50, score=0.7, chunk_id="ecs")
EKS = make_doc("EKS runs Kubernetes.", "AWS Overview", 51, score=0.65, chunk_id="eks")
SHARED = make_doc("Both run containers on AWS.", "AWS Overview", 52, score=0.6, chunk_id="both")

REPORT = GroundedAnswer(
    found=True,
    answer="ECS runs containers [1]. EKS runs Kubernetes [2].",
    cited_passages=[1, 2],
)


def _llm(**kwargs):
    kwargs.setdefault("response", REPORT)
    kwargs.setdefault("plan", [ECS_Q, EKS_Q])
    return FakeLLM(route="research", **kwargs)


def _run(llm, retriever, **build_kwargs):
    return build_graph(retriever, llm, **build_kwargs).invoke({"question": QUESTION})


def test_each_sub_question_is_searched_and_the_results_are_merged():
    retriever = FakeRetriever(by_query={ECS_Q: [ECS, SHARED], EKS_Q: [EKS, SHARED]})
    result = _run(_llm(), retriever)

    assert sorted(retriever.queries) == sorted([ECS_Q, EKS_Q])
    assert result["route"] == "research"
    assert result["sub_questions"] == [ECS_Q, EKS_Q]
    assert result["tried_queries"] == [ECS_Q, EKS_Q]
    # best passage of each sub-question first, then the next, with the shared one counted once
    assert [c["chunk_id"] for c in result["chunks"]] == ["ecs", "eks", "both"]
    assert result["found"] is True
    assert [c["number"] for c in result["citations"]] == [1, 2]


def test_one_aspect_cannot_crowd_out_the_others():
    many = [
        make_doc(f"ecs {i}", "AWS Overview", i, score=0.9 - i / 100, chunk_id=f"e{i}")
        for i in range(4)
    ]
    retriever = FakeRetriever(by_query={ECS_Q: many, EKS_Q: [EKS]})
    llm = _llm()
    result = _run(llm, retriever, research=ResearchLimits(max_passages=3))
    assert [c["chunk_id"] for c in result["chunks"]] == ["e0", "eks", "e1"]


def test_passages_per_sub_question_are_limited():
    many = [make_doc(f"ecs {i}", "AWS Overview", i, chunk_id=f"e{i}") for i in range(6)]
    retriever = FakeRetriever(by_query={ECS_Q: many, EKS_Q: [EKS]})
    result = _run(_llm(), retriever, research=ResearchLimits(passages_per_sub_question=2))
    assert len(result["chunks"]) == 3  # 2 from the first sub-question, 1 from the second


def test_research_answers_use_the_report_prompt_and_rag_answers_do_not():
    retriever = FakeRetriever(by_query={ECS_Q: [ECS], EKS_Q: [EKS]})
    llm = _llm()
    _run(llm, retriever)
    assert "short report" in llm.answer_systems[0]

    rag_llm = FakeLLM(REPORT, route="rag")
    build_graph(FakeRetriever(documents=[ECS, EKS]), rag_llm).invoke({"question": "What is ECS?"})
    assert "short report" not in rag_llm.answer_systems[0]


def test_an_unusable_plan_falls_back_to_searching_the_question_itself():
    retriever = FakeRetriever(documents=[ECS, EKS])
    llm = _llm(plan=None)
    result = _run(llm, retriever)
    assert retriever.queries == [QUESTION]
    assert result["sub_questions"] == [QUESTION]
    assert result["found"] is True


def test_the_plan_is_cleaned_and_capped():
    assert clean_sub_questions(["  A  b ", "a B", "", "C", "D", "E"], "Q", 3) == ["A b", "C", "D"]
    assert clean_sub_questions([" ", ""], "Q", 3) == ["Q"]
    assert clean_sub_questions([], "Q", 3) == ["Q"]

    retriever = FakeRetriever(documents=[ECS])
    llm = _llm(plan=["one", "two", "three", "four", "five"])
    result = _run(llm, retriever, research=ResearchLimits(max_sub_questions=2))
    assert result["sub_questions"] == ["one", "two"]


def test_nothing_found_by_any_search_skips_validation():
    retriever = FakeRetriever(documents=[])
    llm = _llm()
    result = _run(llm, retriever)
    assert result["answer"] == NOT_FOUND
    assert llm.validate_calls == 0
    assert llm.calls == 0


def test_a_retry_is_one_refined_search_merged_with_the_passages_already_accepted():
    retriever = FakeRetriever(
        by_query={ECS_Q: [ECS], EKS_Q: [make_doc("unrelated", "AWS Overview", 9, chunk_id="x")]},
        documents=[EKS],  # what the refined query returns
    )
    llm = _llm(
        verdicts=[
            verdict({1: True, 2: False}, sufficient=False, missing="what EKS is"),
            verdict({1: True, 2: True}, sufficient=True),
        ],
        refined=["Amazon EKS Kubernetes service"],
    )
    result = _run(llm, retriever)

    assert llm.plan_calls == 1  # the plan is not redone
    assert "Amazon EKS Kubernetes service" in retriever.queries
    assert [c["chunk_id"] for c in result["chunks"]] == ["ecs", "eks"]
    assert result["retries"] == 1
    assert result["found"] is True


def test_research_answers_are_fact_checked_like_any_other():
    retriever = FakeRetriever(by_query={ECS_Q: [ECS], EKS_Q: [EKS]})
    llm = _llm(verifications=[checks(("EKS runs Kubernetes", False), reason="not stated")])
    result = _run(llm, retriever, max_regenerations=0)
    assert result["found"] is False
    assert result["needs_review"] is True


def test_results_of_an_earlier_question_do_not_carry_over():
    old = {"sub_question": "old", "chunks": []}
    new = {"sub_question": "new", "chunks": []}
    assert collect_hits([old], [new]) == [old, new]
    assert collect_hits(None, [new]) == [new]
    assert collect_hits([old], [RESET_HITS]) == []

def test_default_plan_size_and_the_report_prompt_forbids_invented_comparisons():
    from app.graph.nodes.rag import RESEARCH_PROMPT

    assert ResearchLimits().max_sub_questions == 3
    assert "Never write your own comparison" in RESEARCH_PROMPT