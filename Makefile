.PHONY: up down reset-db logs psql migrate rollback check-db check-llm lint format typecheck test ingest ask

up:
	docker compose up -d db

down:
	docker compose down

reset-db:
	docker compose down -v
	docker compose up -d db

logs:
	docker compose logs -f db

psql:
	docker compose exec db psql -U app -d knowledge

migrate:
	alembic upgrade head

rollback:
	alembic downgrade -1

check-db:
	python scripts/check_db.py

check-llm:
	python scripts/check_llm.py

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

typecheck:
	mypy app

test:
	pytest

ingest:
	@echo "Coming in Step 5: make ingest PATH=data/corpus"

ask:
	@echo "Coming in Step 7: make ask Q=\"your question\""
