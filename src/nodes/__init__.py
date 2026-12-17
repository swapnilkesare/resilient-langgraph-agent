"""Shared helpers for LangGraph node modules."""

from typing import Any

from src import config


def extract_message_text(content: Any) -> str:
    """Normalize string or structured-list LLM message content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return " ".join(parts)
    return str(content)


def build_llm_candidates(
    groq_cls: Any,
    gemini_cls: Any,
    *,
    groq_model: str,
    gemini_model: str,
    temperature: float,
    max_tokens: int,
    timeout: int = 20,
    max_retries: int = 1,
) -> list[tuple[str, Any]]:
    """Instantiate configured Groq and Gemini chat models in priority order.

    Args:
        groq_cls: ``ChatGroq`` class (injected by caller for clean patching).
        gemini_cls: ``ChatGoogleGenerativeAI`` class (injected by caller).
        groq_model: Groq model identifier.
        gemini_model: Gemini model identifier.
        temperature: Sampling temperature.
        max_tokens: Maximum output tokens per invocation.
        timeout: Request timeout in seconds passed to ``ChatGoogleGenerativeAI``.
        max_retries: Maximum client retries passed to ``ChatGoogleGenerativeAI``.

    Returns:
        List of ``(provider_name, llm_instance)`` pairs for configured API keys.
    """
    candidates: list[tuple[str, Any]] = []

    if config.GROQ_API_KEY:
        candidates.append(
            (
                "groq",
                groq_cls(
                    model=groq_model,
                    api_key=config.GROQ_API_KEY,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ),
            )
        )

    if config.GEMINI_API_KEY:
        candidates.append(
            (
                "gemini",
                gemini_cls(
                    model=gemini_model,
                    api_key=config.GEMINI_API_KEY,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                    timeout=timeout,
                    max_retries=max_retries,
                ),
            )
        )

    return candidates
