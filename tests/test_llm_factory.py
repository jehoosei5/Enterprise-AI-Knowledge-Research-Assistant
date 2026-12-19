import logging

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables.fallbacks import RunnableWithFallbacks
from langchain_groq import ChatGroq
from langchain_openai import AzureChatOpenAI

from app.core.config import Settings
from app.graph.schemas import GroundedAnswer
from app.llm.factory import get_chat_model

AZURE = {
    "azure_openai_endpoint": "https://example.openai.azure.com/",
    "azure_openai_api_key": "azure-key",
    "azure_openai_chat_deployment": "chat-deployment",
}


def _settings(**overrides):
    values = {"chat_provider": "groq", "groq_api_key": "groq-key", **AZURE, **overrides}
    return Settings(_env_file=None, **values)


def test_groq_is_the_main_model_and_azure_is_the_fallback():
    llm = get_chat_model(_settings())
    assert isinstance(llm, RunnableWithFallbacks)
    assert isinstance(llm.runnable, ChatGroq)
    assert isinstance(llm.fallbacks[0], AzureChatOpenAI)


def test_main_model_fails_fast_when_a_fallback_exists():
    llm = get_chat_model(_settings())
    assert llm.runnable.max_retries == 1


def test_structured_output_is_available_through_the_fallback():
    structured = get_chat_model(_settings()).with_structured_output(GroundedAnswer)
    assert isinstance(structured, RunnableWithFallbacks)
    assert len(structured.fallbacks) == 1


def test_no_fallback_when_azure_chat_is_not_configured():
    llm = get_chat_model(_settings(azure_openai_chat_deployment=None))
    assert isinstance(llm, ChatGroq)
    assert llm.max_retries == 5  # no fallback, so retrying is the only protection


def test_fallback_can_be_switched_off():
    assert isinstance(get_chat_model(_settings(chat_fallback=False)), ChatGroq)


def test_azure_as_main_falls_back_to_groq():
    llm = get_chat_model(_settings(chat_provider="azure"))
    assert isinstance(llm.runnable, AzureChatOpenAI)
    assert isinstance(llm.fallbacks[0], ChatGroq)


def test_missing_main_model_settings_give_a_clear_error():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        get_chat_model(_settings(groq_api_key=None))


def test_a_failing_main_model_is_answered_by_the_fallback_and_logged(monkeypatch, caplog):
    def broken(self, *args, **kwargs):
        raise RuntimeError("429 rate limit")

    def working(self, *args, **kwargs):
        message = AIMessage(content="answer from azure")
        return ChatResult(generations=[ChatGeneration(message=message)])

    monkeypatch.setattr(ChatGroq, "_generate", broken)
    monkeypatch.setattr(AzureChatOpenAI, "_generate", working)

    with caplog.at_level(logging.WARNING):
        reply = get_chat_model(_settings()).invoke("hello")

    assert reply.content == "answer from azure"
    assert "Groq call failed" in caplog.text
    assert "429 rate limit" in caplog.text