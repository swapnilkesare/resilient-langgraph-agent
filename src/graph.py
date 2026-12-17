"""LangGraph StateGraph assembly for the Resilient LangGraph Agent.

Connects all guardrail, routing, generation, validation, and fallback nodes:
``START -> input_guard -> router -> generator <-> validator -> END``
with conditional edges routing unsafe, off-topic, or exhausted-retry paths
to a safe ``fallback`` refusal node.
"""

from typing import Literal

from langgraph.graph import END, START, StateGraph

from src import config
from src.nodes.generator import generator
from src.nodes.input_guard import input_guard
from src.nodes.router import router
from src.nodes.validator import validator
from src.state import AgentState


def fallback_node(state: AgentState) -> dict[str, str]:
    """Produce a polite, safe refusal or recovery message without crashing."""
    error_message = state.get("error_message") or ""

    if not state.get("is_safe", False):
        reason = error_message or "Your input did not pass safety checks."
        return {
            "final_response": (
                f"Request blocked: {reason} "
                f"Please enter a valid query (up to {config.MAX_INPUT_CHARS} characters)."
            )
        }

    if not state.get("is_on_topic", False):
        lowered = error_message.lower()
        if "no llm api key" in lowered or "failed" in lowered or "ambiguous" in lowered:
            return {
                "final_response": (
                    "I could not verify or process your request due to an upstream "
                    f"model service issue ({error_message}). Please try again shortly."
                )
            }
        return {
            "final_response": (
                f"I can only help with {config.ALLOWED_DOMAIN}. "
                "Please ask a question related to resumes, cover letters, "
                "interviews, or career guidance."
            )
        }

    return {
        "final_response": (
            "I wasn't able to produce a properly formatted response after multiple "
            "attempts. Please rephrase your resume or career question and try again."
        )
    }


def _route_after_input_guard(state: AgentState) -> Literal["router", "fallback"]:
    """Proceed to topic routing only when deterministic input checks pass."""
    return "router" if state.get("is_safe", False) else "fallback"


def _route_after_router(state: AgentState) -> Literal["generator", "fallback"]:
    """Proceed to generation only when the query fits `ALLOWED_DOMAIN`."""
    return "generator" if state.get("is_on_topic", False) else "fallback"


def _route_after_validator(
    state: AgentState,
) -> Literal["end", "retry", "fallback"]:
    """End on valid output, loop back to generator while retries remain, else fallback."""
    if state.get("parsed_output") is not None:
        return "end"
    if state.get("retry_count", 0) <= config.MAX_RETRIES:
        return "retry"
    return "fallback"


def build_graph():
    """Build and compile the resilient LangGraph `StateGraph`."""
    workflow = StateGraph(AgentState)

    workflow.add_node("input_guard", input_guard)
    workflow.add_node("router", router)
    workflow.add_node("generator", generator)
    workflow.add_node("validator", validator)
    workflow.add_node("fallback", fallback_node)

    workflow.add_edge(START, "input_guard")
    workflow.add_conditional_edges(
        "input_guard",
        _route_after_input_guard,
        {
            "router": "router",
            "fallback": "fallback",
        },
    )
    workflow.add_conditional_edges(
        "router",
        _route_after_router,
        {
            "generator": "generator",
            "fallback": "fallback",
        },
    )
    workflow.add_edge("generator", "validator")
    workflow.add_conditional_edges(
        "validator",
        _route_after_validator,
        {
            "end": END,
            "retry": "generator",
            "fallback": "fallback",
        },
    )
    workflow.add_edge("fallback", END)

    return workflow.compile()


graph = build_graph()


def run_agent(user_input: str) -> AgentState:
    """Invoke the compiled agent graph with a clean initial `AgentState`."""
    initial_state: AgentState = {
        "user_input": user_input,
        "is_safe": False,
        "is_on_topic": False,
        "error_message": None,
        "raw_output": None,
        "parsed_output": None,
        "retry_count": 0,
        "final_response": "",
    }
    return graph.invoke(initial_state)
