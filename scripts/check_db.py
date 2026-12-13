"""Step 3 check: can we reach Postgres, is pgvector on, do the tables and indexes exist?"""

import sys

import psycopg

from app.core.config import get_settings

EXPECTED_TABLES = {"documents", "chunks"}
EXPECTED_INDEXES = {"chunks_embedding_hnsw", "chunks_tsv_gin", "chunks_document_id_idx"}


def main() -> int:
    settings = get_settings()
    try:
        conn = psycopg.connect(settings.database_url, connect_timeout=5)
    except psycopg.OperationalError as exc:
        print(f"FAIL  cannot connect: {exc}")
        print("      Is the container running? Try: make up")
        return 1

    with conn, conn.cursor() as cur:
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        row = cur.fetchone()
        print(f"{'OK  ' if row else 'FAIL'}  pgvector extension" + (f" {row[0]}" if row else ""))

        cur.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        tables = {r[0] for r in cur.fetchall()}
        missing_tables = EXPECTED_TABLES - tables
        print(f"{'OK  ' if not missing_tables else 'FAIL'}  tables {sorted(EXPECTED_TABLES)}")

        cur.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")
        indexes = {r[0] for r in cur.fetchall()}
        missing_indexes = EXPECTED_INDEXES - indexes
        print(f"{'OK  ' if not missing_indexes else 'FAIL'}  indexes {sorted(EXPECTED_INDEXES)}")

        if missing_tables or missing_indexes:
            print("      Run: make migrate")
            return 1

        cur.execute(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
        )
        column_type = cur.fetchone()[0]  # e.g. vector(1536)
        expected = f"vector({settings.embedding_dimensions})"
        matches = column_type == expected
        status = "OK  " if matches else "FAIL"
        print(f"{status}  embedding column is {column_type}, expected {expected}")
        return 0 if matches else 1


if __name__ == "__main__":
    sys.exit(main())
