# Enterprise AI Knowledge & Research Assistant

An agentic RAG assistant built with LangGraph: a supervisor routes each request to a RAG,
research or analysis agent, an evidence validator and a citation verifier check the result,
and the system declines to answer when the evidence is not there.

Status: Phase 1 (ingestion and basic RAG), in progress.

## Quick start

```bash
# 1. Python environment
conda env create -f environment.yml
conda activate knowledge-assistant

# 2. Configuration
cp .env.example .env        # then fill in your keys

# 3. Database
make up                     # starts Postgres with pgvector
make migrate                # creates the tables
make check-db

# 4. Model providers
make check-llm
```

No `make` on your machine? Each target in the `Makefile` is a one-line command you can run directly.

## Layout

| Path | Purpose |
|---|---|
| `app/core` | settings, logging |
| `app/llm` | chat and embedding provider interfaces |
| `app/ingestion` | parsers, chunker, embedder, worker |
| `app/retrieval` | vector search |
| `app/graph` | LangGraph state, nodes, graph builder |
| `migrations/` | Alembic database migrations |
| `data/corpus/` | put your source documents here (not committed) |
