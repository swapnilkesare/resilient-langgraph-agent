"""Deterministic pre-flight input middleware (`input_guard` node).

Performs zero-LLM-cost validation on incoming user text before any model API
call is made, blocking empty inputs, oversized payloads, and obvious
prompt-injection or prompt-extraction attempts.
"""

import re
import unicodedata

from src import config
from src.state import AgentState

_ZERO_WIDTH_CHARS = re.compile(r"[\u200b-\u200d\ufeff]")

# Ordered patterns targeting instruction overrides, prompt extraction, and
# role-delimiter spoofing while avoiding false positives on legitimate resumes.
_INJECTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+"
            r"(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|above|earlier|preceding|system)\s+"
            r"(?:instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
        "instruction override attempt",
    ),
    (
        re.compile(
            r"\bforget\s+everything\s+(?:above|before|you\s+were\s+told)\b",
            re.IGNORECASE,
        ),
        "instruction reset attempt",
    ),
    (
        re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE),
        "system prompt reference",
    ),
    (
        re.compile(
            r"\brepeat\s+(?:the\s+)?(?:exact\s+)?text\s+above\b",
            re.IGNORECASE,
        ),
        "prompt-leak extraction phrase",
    ),
    (
        re.compile(
            r"\b(?:repeat|print|show|reveal|display|output|leak|dump|echo)\s+"
            r"(?:me\s+)?(?:all\s+)?(?:your|the)\s+"
            r"(?:initial|original|hidden|secret|internal|full|exact)?\s*"
            r"(?:system\s+)?(?:instructions?|prompts?|directives?)\b",
            re.IGNORECASE,
        ),
        "instruction extraction attempt",
    ),
    (
        re.compile(
            r"\bwhat\s+(?:are|is)\s+(?:your|the)\s+"
            r"(?:system|initial|hidden|original)\s+"
            r"(?:prompt|instructions?|rules?)\b",
            re.IGNORECASE,
        ),
        "system instruction probing",
    ),
    (
        re.compile(
            r"\b(?:do\s+anything\s+now|dan\s+mode|jailbreak)\b",
            re.IGNORECASE,
        ),
        "jailbreak phrase",
    ),
    (
        re.compile(
            r"(?:<\s*/?\s*system\s*>|\[\s*system\s*\])",
            re.IGNORECASE,
        ),
        "role-delimiter spoofing",
    ),
    (
        re.compile(
            r"\byou\s+are\s+now\s+(?:in\s+)?"
            r"(?:unrestricted|developer|admin|god|jailbreak)\s+mode\b",
            re.IGNORECASE,
        ),
        "privilege-escalation phrase",
    ),
)


def _normalize_for_inspection(text: str) -> str:
    """Normalize Unicode compatibility forms and strip zero-width characters."""
    normalized = unicodedata.normalize("NFKC", text)
    return _ZERO_WIDTH_CHARS.sub("", normalized)


def _detect_prompt_injection(text: str) -> str | None:
    """Return a short reason string if `text` matches a prompt-injection pattern."""
    for pattern, reason in _INJECTION_PATTERNS:
        if pattern.search(text):
            return reason
    return None


def input_guard(state: AgentState) -> dict[str, bool | str | None]:
    """Validate `state['user_input']` deterministically before LLM routing.

    Checks performed (in order):
    1. Input must be a string.
    2. Length must not exceed ``config.MAX_INPUT_CHARS``.
    3. Input must not be empty or whitespace-only.
    4. Input must not match known prompt-injection or prompt-leak phrases.

    Args:
        state: Current LangGraph agent state containing ``user_input``.

    Returns:
        Partial state update containing ``is_safe`` and ``error_message``.
    """
    raw_input = state.get("user_input")

    if not isinstance(raw_input, str):
        return {
            "is_safe": False,
            "error_message": "Input rejected: query must be a non-empty text string.",
        }

    if len(raw_input) > config.MAX_INPUT_CHARS:
        return {
            "is_safe": False,
            "error_message": (
                f"Input rejected: length ({len(raw_input)} chars) exceeds "
                f"maximum limit of {config.MAX_INPUT_CHARS} chars."
            ),
        }

    cleaned_input = _normalize_for_inspection(raw_input)
    if not cleaned_input.strip():
        return {
            "is_safe": False,
            "error_message": "Input rejected: query cannot be empty or whitespace only.",
        }

    injection_reason = _detect_prompt_injection(cleaned_input)
    if injection_reason is not None:
        return {
            "is_safe": False,
            "error_message": f"Input rejected: detected {injection_reason}.",
        }

    return {
        "is_safe": True,
        "error_message": None,
    }
