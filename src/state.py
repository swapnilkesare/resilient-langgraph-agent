"""State schema definition for the Resilient LangGraph Agent.

Defines `AgentState`, the shared state dictionary passed between every node
in the LangGraph `StateGraph` lifecycle:

`input_guard` -> `router` -> `generator` <-> `validator` -> `final_response`
"""

from typing import TypedDict


class AgentState(TypedDict):
    """Shared state container flowing through the LangGraph state machine.

    Fields:
        user_input: Raw text submitted by the user before any checks run.
        is_safe: Whether `input_guard` verified the input is non-empty, within
            character limits, and free of prompt-injection patterns.
        is_on_topic: Whether `router` classified the query as within
            `ALLOWED_DOMAIN`.
        error_message: Human- or model-facing description of the latest guard,
            routing, or output-validation failure; ``None`` when healthy.
        raw_output: Unparsed text returned by the LLM in `generator`; ``None``
            before generation runs.
        parsed_output: Structured dictionary extracted and validated from
            `raw_output` by `validator`; ``None`` until validation succeeds.
        retry_count: Number of self-healing retry attempts used so far during
            the generator-validator loop (bounded by `MAX_RETRIES`).
        final_response: Safe, user-facing response returned at graph completion,
            whether from validated output, a polite refusal, or a fallback.
    """

    user_input: str
    """Raw text submitted by the user before any checks run."""

    is_safe: bool
    """True when `input_guard` passes length, non-empty, and injection checks."""

    is_on_topic: bool
    """True when `router` determines the query fits `ALLOWED_DOMAIN`."""

    error_message: str | None
    """Latest guard, routing, or validation error message; None when healthy."""

    raw_output: str | None
    """Unparsed string returned by the LLM generator; None before generation."""

    parsed_output: dict | None
    """Validated dictionary parsed from `raw_output`; None until valid."""

    retry_count: int
    """Count of generator retries attempted after validation errors."""

    final_response: str
    """Final safe response surfaced to the user at the end of the graph run."""
