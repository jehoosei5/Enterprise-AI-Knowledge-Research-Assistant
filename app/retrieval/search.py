"""Vector search over the chunks table."""

from dataclasses import dataclass

import psycopg
from langchain_core.embeddings import Embeddings

SEARCH_SQL = """
    SELECT c.id, d.title, c.page, c.section, c.text,
           1 - (c.embedding <=> %s::vector) AS score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE d.status = 'indexed'
    ORDER BY c.embedding <=> %s::vector
    LIMIT %s
"""


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_title: str
    page: int | None
    section: str | None
    text: str
    score: float  # cosine similarity: 1.0 means identical direction, near 0 means unrelated

    @property
    def citation(self) -> str:
        """Short label for answers, e.g. 'AWS Overview, p. 46'."""
        if self.page is None:
            return self.document_title
        return f"{self.document_title}, p. {self.page}"


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(str(x) for x in vector) + "]"


def search_chunks(
    conn: psycopg.Connection,
    embedder: Embeddings,
    query: str,
    top_k: int = 5,
    min_score: float | None = None,
) -> list[RetrievedChunk]:
    """Embed the query and return the closest chunks, best first.

    `page` is the page where the chunk starts. If `min_score` is set, weaker matches are dropped.
    """
    query = query.strip()
    if not query:
        return []

    literal = _vector_literal(embedder.embed_query(query))
    rows = conn.execute(SEARCH_SQL, (literal, literal, top_k)).fetchall()
    results = [
        RetrievedChunk(
            chunk_id=str(row[0]),
            document_title=row[1],
            page=row[2],
            section=row[3],
            text=row[4],
            score=float(row[5]),
        )
        for row in rows
    ]
    if min_score is not None:
        results = [chunk for chunk in results if chunk.score >= min_score]
    return results