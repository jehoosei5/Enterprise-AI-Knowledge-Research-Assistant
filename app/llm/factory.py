from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_groq import ChatGroq
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from app.core.config import Settings


def _require(value: object, name: str) -> None:
    if not value:
        raise ValueError(f"{name} is not set. Add it to your .env file.")


def get_chat_model(settings: Settings, temperature: float = 0.0) -> BaseChatModel:
    """Return the LangChain chat model named in CHAT_PROVIDER (groq or azure)."""
    if settings.chat_provider == "groq":
        _require(settings.groq_api_key, "GROQ_API_KEY")
        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=temperature,
            max_retries=5,
        )

    _require(settings.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT")
    _require(settings.azure_openai_api_key, "AZURE_OPENAI_API_KEY")
    _require(settings.azure_openai_chat_deployment, "AZURE_OPENAI_CHAT_DEPLOYMENT")
    return AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        azure_deployment=settings.azure_openai_chat_deployment,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        temperature=temperature,
        max_retries=5,
    )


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