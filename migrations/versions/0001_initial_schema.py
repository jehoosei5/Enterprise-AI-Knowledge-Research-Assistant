"""documents and chunks, with vector and full-text indexes

Revision ID: 0001
Revises:
Create Date: 2026-12-13
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

# Must match EMBEDDING_DIMENSIONS (1536 for text-embedding-3-small).
# Changing the embedding model later means a new migration and re-embedding every chunk.
EMBEDDING_DIMENSIONS = 1536


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.execute(
        """
        CREATE TABLE documents (
            id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            title       TEXT NOT NULL,
            source_path TEXT NOT NULL UNIQUE,
            checksum    TEXT NOT NULL,
            status      TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'indexed', 'failed')),
            error       TEXT,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )

    op.execute(
        f"""
        CREATE TABLE chunks (
            id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            page        INTEGER,
            section     TEXT,
            text        TEXT NOT NULL,
            embedding   vector({EMBEDDING_DIMENSIONS}) NOT NULL,
            tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
            metadata    JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            UNIQUE (document_id, chunk_index)
        )
        """
    )

    op.execute("CREATE INDEX chunks_document_id_idx ON chunks (document_id)")
    op.execute("CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)")
    op.execute("CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS chunks")
    op.execute("DROP TABLE IF EXISTS documents")
