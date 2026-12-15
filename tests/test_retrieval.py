import psycopg
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.core.config import get_settings
from app.retrieval.search import RetrievedChunk, search_chunks


@pytest.fixture
def conn():
    """A connection whose changes are rolled back, so real data is never touched."""
    try:
        connection = psycopg.connect(get_settings().database_url, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("database is not running")
    yield connection
    connection.rollback()
    connection.close()


def _vector(embedder, text):
    return "[" + ",".join(str(x) for x in embedder.embed_query(text)) + "]"


def test_exact_text_is_the_top_hit_with_page_and_title(conn):
    embedder = DeterministicFakeEmbedding(size=1536)
    text = "Zebra crossing regulations for unit test only"
    document_id = conn.execute(
        "INSERT INTO documents (title, source_path, checksum, status) "
        "VALUES ('Test Doc', '/tmp/test-doc.txt', 'x', 'indexed') RETURNING id"
    ).fetchone()[0]
    conn.execute(
        "INSERT INTO chunks (document_id, chunk_index, page, text, embedding) "
        "VALUES (%s, 0, 7, %s, %s::vector)",
        (document_id, text, _vector(embedder, text)),
    )

    results = search_chunks(conn, embedder, text, top_k=3)

    assert results[0].text == text
    assert results[0].page == 7
    assert results[0].document_title == "Test Doc"
    assert results[0].score == pytest.approx(1.0, abs=1e-6)
    assert results[0].citation == "Test Doc, p. 7"


def test_min_score_drops_weak_matches(conn):
    embedder = DeterministicFakeEmbedding(size=1536)
    assert search_chunks(conn, embedder, "anything at all", top_k=5, min_score=0.9999) == []


def test_blank_query_returns_nothing(conn):
    assert search_chunks(conn, DeterministicFakeEmbedding(size=1536), "   ") == []


def test_citation_without_page():
    chunk = RetrievedChunk("1", "Notes", None, None, "text", 0.5)
    assert chunk.citation == "Notes"