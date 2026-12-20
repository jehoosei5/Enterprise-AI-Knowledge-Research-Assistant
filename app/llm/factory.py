import logging
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from app.core.config import Settings

logger = logging.getLogger(__name__)


def _require(value: object, name: str) -> None:
    if not value:
        raise ValueError(f"{name} is not set. Add it to your .env file.")


class _LogFailures(BaseCallbackHandler):
    """Writes a warning whenever a model call fails, so a switch to the fallback is visible."""

    def __init__(self, name: str) -> None:
        self.name = name

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        logger.warning(
            "%s call failed (%s: %s)", self.name, type(error).__name__, str(error)[:150]
        )


def _groq_ready(settings: Settings) -> bool:
    return bool(settings.groq_api_key)


def _azure_ready(settings: Settings) -> bool:
    return bool(
        settings.azure_openai_endpoint
        and settings.azure_openai_api_key
        and settings.azure_openai_chat_deployment
    )


def _build_groq(settings: Settings, temperature: float, max_retries: int) -> ChatGroq:
    _require(settings.groq_api_key, "GROQ_API_KEY")
    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=temperature,
        max_retries=max_retries,
        timeout=settings.llm_timeout_seconds,
        callbacks=[_LogFailures("Groq")],
    )


def _build_azure(settings: Settings, temperature: float, max_retries: int) -> AzureChatOpenAI:
    _require(settings.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT")
    _require(settings.azure_openai_api_key, "AZURE_OPENAI_API_KEY")
    _require(settings.azure_openai_chat_deployment, "AZURE_OPENAI_CHAT_DEPLOYMENT")
    return AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        azure_deployment=settings.azure_openai_chat_deployment,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        temperature=temperature,
        max_retries=max_retries,
        timeout=settings.llm_timeout_seconds,
        callbacks=[_LogFailures("Azure OpenAI")],
    )


def get_chat_model(settings: Settings, temperature: float = 0.0) -> Runnable:
    """The chat model named in CHAT_PROVIDER, with the other provider as a fallback.

    The result supports `.invoke(...)` and `.with_structured_output(Schema)`, and when a fallback
    is configured every call that fails on the main model is retried on the fallback.
    """
    builders = {"groq": _build_groq, "azure": _build_azure}
    ready = {"groq": _groq_ready, "azure": _azure_ready}
    primary_name = settings.chat_provider
    fallback_name = "azure" if primary_name == "groq" else "groq"

    use_fallback = settings.chat_fallback and ready[fallback_name](settings)
    # With a fallback available, fail fast on the main model instead of waiting through the
    # long retry delays that rate limiting causes.
    primary = builders[primary_name](settings, temperature, 0 if use_fallback else 5)

    if not use_fallback:
        if settings.chat_fallback:
            logger.info("no fallback chat model configured for %s", fallback_name)
        return primary

    fallback = builders[fallback_name](settings, temperature, 3)
    logger.info("chat model: %s, with %s as fallback", primary_name, fallback_name)
    return primary.with_fallbacks([fallback])


def get_embedder(settings: Settings) -> Embeddings:
    """Embeddings always come from Azure OpenAI (Groq has no embedding models)."""
    _require(settings.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT")
    _require(settings.azure_openai_api_key, "AZURE_OPENAI_API_KEY")
    _require(settings.azure_openai_embedding_deployment, "AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    return AzureOpenAIEmbeddings(
        azure_endpoint=settings.azure_openai_endpoint,
        azure_deployment=settings.azure_openai_embedding_deployment,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        model="text-embedding-3-small",  # only used to pick the tokenizer
        chunk_size=settings.embedding_batch_size,
        max_retries=5,
    )