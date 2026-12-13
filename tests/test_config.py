from app.core.config import Settings


def test_defaults_match_embedding_model():
    settings = Settings(_env_file=None)
    assert settings.embedding_dimensions == 1536
    assert settings.chat_provider == "groq"


def test_sqlalchemy_url_names_the_psycopg_driver():
    settings = Settings(_env_file=None, database_url="postgresql://u:p@host:5432/db")
    assert settings.sqlalchemy_url == "postgresql+psycopg://u:p@host:5432/db"


def test_overrides_from_environment(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "azure")
    monkeypatch.setenv("CHUNK_SIZE_TOKENS", "800")
    settings = Settings(_env_file=None)
    assert settings.chat_provider == "azure"
    assert settings.chunk_size_tokens == 800
