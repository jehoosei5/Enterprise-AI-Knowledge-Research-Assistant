"""Step 4 check: do the chat model and the embedder both answer?

    python scripts/check_llm.py
    python scripts/check_llm.py --test-fallback   (breaks the main model on purpose)
"""

import argparse
import sys

from app.core.config import get_settings
from app.core.logging import configure_logging, new_run_id
from app.llm.factory import get_chat_model, get_embedder


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the chat model and the embedder.")
    parser.add_argument(
        "--test-fallback",
        action="store_true",
        help="break the main model on purpose, so the fallback has to answer",
    )
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)
    new_run_id()
    ok = True

    if args.test_fallback:
        bad_name = "this-model-does-not-exist"
        if settings.chat_provider == "groq":
            settings = settings.model_copy(update={"groq_model": bad_name})
        else:
            settings = settings.model_copy(update={"azure_openai_chat_deployment": bad_name})
        print(f"Fallback test: main model ({settings.chat_provider}) set to a name that fails")

    print(f"Chat provider: {settings.chat_provider} (fallback enabled: {settings.chat_fallback})")
    try:
        chat = get_chat_model(settings)
        reply = chat.invoke("Reply with exactly five words about databases.")
        model = reply.response_metadata.get("model_name") or reply.response_metadata.get("model")
        print(f"OK    chat answered: {str(reply.content).strip()!r} (model: {model})")
    except Exception as exc:  # a check script should report, not crash
        ok = False
        print(f"FAIL  chat: {type(exc).__name__}: {exc}")

    if args.test_fallback:
        return 0 if ok else 1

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