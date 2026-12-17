"""Ask a question and get a cited answer.

    python scripts/ask.py "What is AWS Cloud9?"
    python scripts/ask.py -v "What is Azure Kubernetes Service?"   (-v shows the full trail)
"""

import argparse
import sys

from app.core.config import get_settings
from app.core.logging import configure_logging, new_run_id
from app.graph.build import build_graph
from app.llm.factory import get_chat_model, get_embedder
from app.retrieval.retriever import get_retriever


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the knowledge base a question.")
    parser.add_argument("question", nargs="+", help="your question")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show the route and retrieved passages"
    )
    args = parser.parse_args()
    question = " ".join(args.question)

    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    settings = get_settings()
    configure_logging(settings.log_level)
    new_run_id()

    retriever = get_retriever(
        settings, get_embedder(settings), min_score=settings.retrieval_min_score
    )
    graph = build_graph(
        retriever,
        get_chat_model(settings),
        max_question_chars=settings.max_question_chars,
        max_retries=settings.max_evidence_retries,
        max_regenerations=settings.max_regenerations
    )
    result = graph.invoke({"question": question})

    if args.verbose:
        if result.get("blocked"):
            print("Blocked by guardrails.")
        else:
            print(f"Route: {result.get('route', '-')}")
        queries = result.get("tried_queries", [])
        if queries:
            print("Searches:")
            for number, query in enumerate(queries, start=1):
                print(f"  {number}. {query}")
        verdict = result.get("verdict")
        if verdict:
            state = "sufficient" if verdict["sufficient"] else "insufficient"
            missing = f" (missing: {verdict['missing']})" if verdict["missing"] else ""
            print(f"Evidence check: {state}{missing}, passages dropped: {verdict['dropped']}")
        check = result.get("verification")
        if check:
            if not check["checked"]:
                print("Fact-check: skipped (the verifier gave no usable result)")
            elif check["passed"]:
                print(f"Fact-check: passed ({check.get('claims', '?')} claim(s) supported)")
            else:
                print(f"Fact-check: failed, unsupported: {check['unsupported']}")
            print(f"Answer rewrites: {result.get('regenerations', 0)}")    
        chunks = result.get("chunks", [])
        if chunks:
            print(f"Passages used ({len(chunks)}):")
            for number, chunk in enumerate(chunks, start=1):
                snippet = " ".join(chunk["text"].split())[:100]
                print(f"  [{number}] {chunk['score']:.3f} {chunk['citation']}  {snippet}")
        print()

    print(result["answer"])
    if result.get("citations"):
        print("\nSources:")
        for citation in result["citations"]:
            print(f"  [{citation['number']}] {citation['label']}")
    return 0 if result["found"] else 1


if __name__ == "__main__":
    sys.exit(main())