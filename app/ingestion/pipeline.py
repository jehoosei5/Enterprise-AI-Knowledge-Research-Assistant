"""Ingest one file: load, clean, chunk, embed, store. Safe to run again on the same file."""

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import psycopg
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import TextSplitter
from psycopg.types.json import Jsonb

from app.ingestion.chunker import chunk_pages
from app.ingestion.cleaner import clean_pages
from app.ingestion.loaders import load_pages

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    path: Path
    status: str  # "indexed", "skipped" or "failed"
    chunks: int = 0
    error: str | None = None


def file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _title_from(path: Path) -> str:
    return re.sub(r"[_\-]+", " ", path.stem).strip()


def _vector_literal(vector: list[float]) -> str:
    """pgvector accepts '[0.1,0.2,...]' cast with ::vector, so no extra adapter is needed."""
    return "[" + ",".join(str(x) for x in vector) + "]"


def ingest_file(
    conn: psycopg.Connection,
    path: Path,
    embedder: Embeddings,
    splitter: TextSplitter,
) -> IngestResult:
    source_path = path.resolve().as_posix()
    checksum = file_checksum(path)

    row = conn.execute(
        "SELECT id, checksum, status FROM documents WHERE source_path = %s", (source_path,)
    ).fetchone()

    if row and row[1] == checksum and row[2] == "indexed":
        return IngestResult(path, "skipped")

    if row:
        document_id = row[0]
        conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
        conn.execute(
            "UPDATE documents SET title = %s, checksum = %s, status = 'pending', error = NULL, "
            "updated_at = now() WHERE id = %s",
            (_title_from(path), checksum, document_id),
        )
    else:
        document_id = conn.execute(
            "INSERT INTO documents (title, source_path, checksum) VALUES (%s, %s, %s) RETURNING id",
            (_title_from(path), source_path, checksum),
        ).fetchone()[0]
    conn.commit()

    try:
        pages = clean_pages(load_pages(path))
        chunks = chunk_pages(pages, splitter)
        if not chunks:
            raise ValueError("no text could be extracted from this file")

        logger.info("%s: %d pages -> %d chunks, embedding", path.name, len(pages), len(chunks))
        vectors = embedder.embed_documents([chunk.page_content for chunk in chunks])

        rows = [
            (
                document_id,
                chunk.metadata["chunk_index"],
                chunk.metadata["page"],
                chunk.metadata["section"],
                chunk.page_content,
                _vector_literal(vector),
                Jsonb({"source": path.name}),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, chunk_index, page, section, text, embedding, "
                "metadata) VALUES (%s, %s, %s, %s, %s, %s::vector, %s)",
                rows,
            )
        conn.execute(
            "UPDATE documents SET status = 'indexed', error = NULL, updated_at = now() "
            "WHERE id = %s",
            (document_id,),
        )
        conn.commit()
        return IngestResult(path, "indexed", chunks=len(chunks))

    except Exception as exc:
        conn.rollback()
        logger.exception("failed to ingest %s", path.name)
        conn.execute(
            "UPDATE documents SET status = 'failed', error = %s, updated_at = now() WHERE id = %s",
            (str(exc)[:2000], document_id),
        )
        conn.commit()
        return IngestResult(path, "failed", error=str(exc))