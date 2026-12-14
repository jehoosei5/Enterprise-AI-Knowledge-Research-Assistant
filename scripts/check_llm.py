"""Step 4 check: do the chat model and the embedder both answer?"""

import sys

from app.core.config import get_settings
from app.core.logging import configure_logging, new_run_id
from app.llm.factory import get_chat_model, get_embedder


def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    new_run_id()
    ok = True

    print(f"Chat provider: {settings.chat_provider}")
    try:
        chat = get_chat_model(settings)
        reply = chat.invoke("Reply with exactly five words about databases.")
        print(f"OK    chat answered: {str(reply.content).strip()!r}")
    except Exception as exc:  # a check script should report, not crash
        ok = False
        print(f"FAIL  chat: {type(exc).__name__}: {exc}")

    try:
        embedder = get_embedder(settings)
        vectors = embedder.embed_documents(["hello", "public financial management"])
        size = len(vectors[0])
        matches = size == settings.embedding_dimensions and len(vectors) == 2
        ok = ok and matches
        status = "OK  " if matches else "FAIL"
        print(
            f"{status}  embeddings: {len(vectors)} vectors of {size} dimensions "
            f"(expected {settings.embedding_dimensions})"
        )
    except Exception as exc:
        ok = False
        print(f"FAIL  embeddings: {type(exc).__name__}: {exc}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())