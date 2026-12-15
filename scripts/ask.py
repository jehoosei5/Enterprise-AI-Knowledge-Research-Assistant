"""Step 7: ask a question and get a cited answer.

    python scripts/ask.py "What is AWS Cloud9?"
    python scripts/ask.py -v "What is Azure Kubernetes Service?"   (-v shows retrieved passages)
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
    parser.add_argument("-v", "--verbose", action="store_true", help="show retrieved passages")
    args = parser.parse_args()
    question = " ".join(args.question)

    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    settings = get_settings()
    configure_logging(settings.log_level)
    new_run_id()

    retriever = get_retriever(
        settings, get_embedder(settings), min_score=settings.retrieval_min_score
    )
    graph = build_graph(retriever, get_chat_model(settings))
    result = graph.invoke({"question": question})

    if args.verbose:
        print(f"Retrieved {len(result['chunks'])} passage(s) above the score floor:")
        for number, chunk in enumerate(result["chunks"], start=1):
            snippet = " ".join(chunk["text"].split())[:100]
            print(f"  [{number}] {chunk['score']:.3f} {chunk['citation']}  {snippet}")
        print()

    print(result["answer"])
    if result["citations"]:
        print("\nSources:")
        for citation in result["citations"]:
            print(f"  [{citation['number']}] {citation['label']}")
    return 0 if result["found"] else 1


if __name__ == "__main__":
    sys.exit(main())