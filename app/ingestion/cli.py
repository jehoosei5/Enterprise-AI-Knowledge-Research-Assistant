"""Ingest every supported file in a folder:  python -m app.ingestion.cli data/corpus"""

import argparse
import sys
import time
from pathlib import Path

import psycopg

from app.core.config import get_settings
from app.core.logging import configure_logging, new_run_id
from app.ingestion.chunker import make_splitter
from app.ingestion.loaders import SUPPORTED_SUFFIXES
from app.ingestion.pipeline import ingest_file
from app.llm.factory import get_embedder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest documents into the knowledge base.")
    parser.add_argument("folder", type=Path, help="folder containing PDF, DOCX, MD or TXT files")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    run_id = new_run_id()

    if not args.folder.is_dir():
        print(f"Not a folder: {args.folder}")
        return 2

    files = sorted(p for p in args.folder.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not files:
        print(f"No supported files found in {args.folder} ({sorted(SUPPORTED_SUFFIXES)})")
        return 1

    print(f"Run {run_id}: ingesting {len(files)} file(s) from {args.folder}")
    embedder = get_embedder(settings)
    splitter = make_splitter(settings)

    counts = {"indexed": 0, "skipped": 0, "failed": 0}
    total_chunks = 0
    started = time.perf_counter()

    with psycopg.connect(settings.database_url) as conn:
        for path in files:
            file_started = time.perf_counter()
            result = ingest_file(conn, path, embedder, splitter)
            counts[result.status] += 1
            total_chunks += result.chunks
            seconds = time.perf_counter() - file_started
            detail = (
                f"{result.chunks} chunks" if result.status == "indexed" else (result.error or "")
            )
            print(f"  {result.status.upper():8} {path.name}  {detail or ''}  ({seconds:.1f}s)")

    elapsed = time.perf_counter() - started
    print(
        f"Done in {elapsed:.1f}s: {counts['indexed']} indexed, {counts['skipped']} skipped, "
        f"{counts['failed']} failed, {total_chunks} chunks stored"
    )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())