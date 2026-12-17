"""Output validation node (`validator`).

Validates `raw_output` against a strict Pydantic schema (`summary`,
`strengths`, `improvements`). On validation failure, increments `retry_count`
and populates `error_message` for the self-healing loop back to `generator`.
On success, stores `parsed_output` and formats a clean Markdown `final_response`.
"""

from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.state import AgentState


class StructuredResponse(BaseModel):
    """Strict Pydantic schema enforced on LLM generator outputs."""

    summary: str = Field(..., min_length=1, description="Overall assessment.")
    strengths: list[str] = Field(
        ..., min_length=1, description="Identified strengths."
    )
    improvements: list[str] = Field(
        ..., min_length=1, description="Actionable improvements."
    )

    @field_validator("summary")
    @classmethod
    def _validate_non_blank_summary(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("summary must not be blank.")
        return stripped

    @field_validator("strengths", "improvements")
    @classmethod
    def _validate_non_empty_items(cls, items: list[str]) -> list[str]:
        cleaned = [
            item.strip() for item in items if isinstance(item, str) and item.strip()
        ]
        if len(cleaned) != len(items) or not cleaned:
            raise ValueError("must contain one or more non-empty strings.")
        return cleaned


def _format_markdown_response(parsed: dict[str, Any]) -> str:
    """Format validated JSON fields as clean, crash-proof Markdown."""
    strengths_md = "\n".join(f"- {item}" for item in parsed["strengths"])
    improvements_md = "\n".join(f"- {item}" for item in parsed["improvements"])
    return (
        f"### Summary\n{parsed['summary']}\n\n"
        f"### Strengths\n{strengths_md}\n\n"
        f"### Improvements\n{improvements_md}"
    )


def validator(state: AgentState) -> dict[str, Any]:
    """Validate `state['raw_output']` as structured JSON using Pydantic.

    Args:
        state: Current LangGraph agent state.

    Returns:
        Partial state update:
        - When valid: ``parsed_output``, ``error_message=None``, and formatted
          ``final_response``.
        - When invalid: ``parsed_output=None``, incremented ``retry_count``, and
          descriptive ``error_message``.
    """
    raw_output = state.get("raw_output")
    next_retry_count = state.get("retry_count", 0) + 1

    if not isinstance(raw_output, str) or not raw_output.strip():
        return {
            "parsed_output": None,
            "retry_count": next_retry_count,
            "error_message": state.get("error_message")
            or (
                "Validation error: generator returned empty output. "
                "Return a raw JSON object with 'summary', 'strengths', and 'improvements'."
            ),
        }

    candidate = raw_output.strip()
    try:
        validated = StructuredResponse.model_validate_json(candidate)
    except ValidationError as exc:
        fence_hint = (
            " Remove any ```json markdown code fences and output raw JSON only."
            if "```" in candidate
            else ""
        )
        return {
            "parsed_output": None,
            "retry_count": next_retry_count,
            "error_message": (
                f"Validation failed: {exc}.{fence_hint} "
                "Return ONLY valid JSON with string 'summary' and non-empty "
                "string lists 'strengths' and 'improvements'."
            ),
        }

    parsed = validated.model_dump()
    return {
        "parsed_output": parsed,
        "error_message": None,
        "final_response": _format_markdown_response(parsed),
    }
