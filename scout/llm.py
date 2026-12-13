"""Model factory: one place that knows about providers, retries and fallbacks."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda

from . import config


class MalformedOutput(ValueError):
    """The model answered, but not in the requested schema."""


def _build(provider: str, model: str, max_tokens: int, effort: str = "medium") -> BaseChatModel:
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        # GPT-5 models are reasoning models: no temperature; depth is set with reasoning effort.
        # Chat Completions refuses function tools together with reasoning, so use the Responses API.
        return ChatOpenAI(model=model, max_tokens=max_tokens, reasoning={"effort": effort},
                          use_responses_api=True, timeout=180, max_retries=2)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=0, max_output_tokens=max_tokens, timeout=120, max_retries=2)
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}' (use openai or google)")


@lru_cache(maxsize=8)
def chat_model(tier: str = "main") -> BaseChatModel:
    """tier='main' for judgement and writing, 'fast' for high-volume batch extraction."""
    if tier == "main":
        return _build(config.LLM_PROVIDER, config.LLM_MODEL, 16000, effort="medium")
    return _build(config.LLM_PROVIDER, config.LLM_FAST_MODEL, 16000, effort="low")


@lru_cache(maxsize=2)
def _fallback_model() -> BaseChatModel | None:
    if not (config.LLM_FALLBACK_PROVIDER and config.LLM_FALLBACK_MODEL):
        return None
    return _build(config.LLM_FALLBACK_PROVIDER, config.LLM_FALLBACK_MODEL, 16000)


def _require(result: Any) -> Any:
    if result is None:
        raise MalformedOutput("model returned no parsable structured output")
    return result


def structured(schema: type, tier: str = "main") -> Runnable:
    """Model -> validated Pydantic object.

    1. with_structured_output: the provider's tool/JSON mode, validated by Pydantic.
    2. A None result (model ignored the schema) is turned into an exception...
    3. ...so .with_retry re-asks once on malformed output or a transient API error.
    4. If a fallback model is configured, it gets the same request after that.
    """
    def chain_for(model: BaseChatModel) -> Runnable:
        # OpenAI uses strict JSON-schema output by default (see LLMOutput in schemas.py).
        return model.with_structured_output(schema) | RunnableLambda(_require)

    chain = chain_for(chat_model(tier)).with_retry(stop_after_attempt=2)
    fallback = _fallback_model()
    if fallback is not None:
        chain = chain.with_fallbacks([chain_for(fallback).with_retry(stop_after_attempt=2)])
    return chain


def model_label() -> str:
    label = f"{config.LLM_PROVIDER}:{config.LLM_MODEL} (batches: {config.LLM_FAST_MODEL})"
    if config.LLM_FALLBACK_MODEL:
        label += f", fallback {config.LLM_FALLBACK_PROVIDER}:{config.LLM_FALLBACK_MODEL}"
    return label
