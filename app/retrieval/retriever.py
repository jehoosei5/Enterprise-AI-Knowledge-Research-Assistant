"""A LangChain retriever, so LangGraph nodes can call retriever.invoke("question")."""

import psycopg
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from app.core.config import Settings
from app.retrieval.search import search_chunks


class PgVectorRetriever(BaseRetriever):
    embedder: Embeddings
    database_url: str
    top_k: int = 5
    min_score: float | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        # One short-lived connection per call keeps this simple. Add a pool in Phase 3.
        with psycopg.connect(self.database_url) as conn:
            chunks = search_chunks(conn, self.embedder, query, self.top_k, self.min_score)
        return [
            Document(
                page_content=chunk.text,
                metadata={
                    "chunk_id": chunk.chunk_id,
                    "title": chunk.document_title,
                    "page": chunk.page,
                    "section": chunk.section,
                    "score": chunk.score,
                    "citation": chunk.citation,
                },
            )
            for chunk in chunks
        ]


def get_retriever(
    settings: Settings, embedder: Embeddings, min_score: float | None = None
) -> PgVectorRetriever:
    return PgVectorRetriever(
        embedder=embedder,
        database_url=settings.database_url,
        top_k=settings.top_k,
        min_score=min_score,
    )