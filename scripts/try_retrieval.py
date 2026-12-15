"""Step 6 check: try questions against the knowledge base and look at what comes back.

One question:    python scripts/try_retrieval.py "What is AWS Cloud Map?"
Many questions:  python scripts/try_retrieval.py --file data/questions.json
Options:         -k 5   number of chunks to show
"""

import argparse
import json
import sys
from pathlib import Path

import psycopg

from app.core.config import get_settings
from app.llm.factory import get_embedder
from app.retrieval.search import RetrievedChunk, search_chunks

SNIPPET_CHARS = 220


def _snippet(text: str) -> str:
    return " ".join(text.split())[:SNIPPET_CHARS]


def _print_results(results: list[RetrievedChunk]) -> None:
    for rank, chunk in enumerate(results, start=1):
        where = f"p.{chunk.page}" if chunk.page is not None else "no page"
        print(f"  {rank}. score {chunk.score:.3f}  {where}")
        print(f"     {_snippet(chunk.text)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Try retrieval on your documents.")
    parser.add_argument("question", nargs="?", help="a single question to search for")
    parser.add_argument("--file", type=Path, help="JSON file with a list of questions")
    parser.add_argument("-k", type=int, default=None, help="chunks to retrieve (default TOP_K)")
    args = parser.parse_args()

    if not args.question and not args.file:
        parser.error("give a question, or --file with a list of questions")

    # Windows consoles cannot print every character found in PDFs, so replace instead of crashing
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]

    settings = get_settings()
    top_k = args.k or settings.top_k
    embedder = get_embedder(settings)

    if args.file:
        items = json.loads(args.file.read_text(encoding="utf-8"))
    else:
        items = [{"question": args.question}]

    hits = 0
    judged = 0
    with psycopg.connect(settings.database_url) as conn:
        for item in items:
            question = item["question"]
            expected = set(item.get("pages", []))
            results = search_chunks(conn, embedder, question, top_k)

            print(f"\nQ: {question}")
            if not results:
                print("  (no results: is anything ingested?)")
                continue
            _print_results(results)

            if expected:
                judged += 1
                found = expected & {chunk.page for chunk in results}
                hits += bool(found)
                verdict = "HIT " if found else "MISS"
                print(f"  {verdict} expected pages {sorted(expected)}")

    if judged:
        print(f"\nHit rate@{top_k}: {hits}/{judged} ({hits / judged:.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())