"""Configuration settings for the Resilient LangGraph Agent.

Loads environment variables from a local `.env` file via `python-dotenv`
(including LLM provider credentials and optional LangSmith tracing settings)
and defines deterministic guardrail constants used across graph nodes.
"""

import os

from dotenv import load_dotenv

# Populate os.environ from `.env` if present (does not override already-set
# shell environment variables). LangSmith settings (LANGCHAIN_TRACING_V2,
# LANGCHAIN_API_KEY, LANGCHAIN_PROJECT) are also picked up automatically.
load_dotenv()

GROQ_API_KEY: str | None = (os.getenv("GROQ_API_KEY") or "").strip() or None
"""API key for Groq inference (primary or fallback LLM provider)."""

GEMINI_API_KEY: str | None = (os.getenv("GEMINI_API_KEY") or "").strip() or None
"""API key for Google Gemini inference (primary or fallback LLM provider)."""

MAX_INPUT_CHARS: int = 2000
"""Maximum character length permitted before `input_guard` rejects the request."""

MAX_RETRIES: int = 2
"""Maximum generator retry attempts allowed when `validator` detects bad output."""

ALLOWED_DOMAIN: str = "Resume Review and Career Advice"
"""Authorized topic boundary enforced by `router` to prevent off-topic API drain."""


def validate_api_keys() -> str:
    """Confirm at least one LLM provider API key is configured.

    Returns:
        Active provider name: ``"groq"`` if ``GROQ_API_KEY`` is set, otherwise
        ``"gemini"`` if ``GEMINI_API_KEY`` is set.

    Raises:
        ValueError: If neither ``GROQ_API_KEY`` nor ``GEMINI_API_KEY`` is set.
    """
    if GROQ_API_KEY:
        return "groq"
    if GEMINI_API_KEY:
        return "gemini"
    raise ValueError(
        "No LLM API key found. Set GROQ_API_KEY or GEMINI_API_KEY in your .env file."
    )
