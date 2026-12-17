"""Interactive CLI entry point for testing the Resilient LangGraph Agent."""

from src import config
from src.graph import run_agent


def main() -> None:
    """Run an interactive terminal loop against the compiled LangGraph agent."""
    print("Resilient LangGraph Agent")
    print(f"Allowed domain: {config.ALLOWED_DOMAIN}")
    print(f"Max input length: {config.MAX_INPUT_CHARS} characters")
    if not (config.GROQ_API_KEY or config.GEMINI_API_KEY):
        print(
            "Warning: Neither GROQ_API_KEY nor GEMINI_API_KEY is set. "
            "Input guard checks still work locally; LLM steps require an API key."
        )
    print("Type 'exit' or 'quit' (or press Ctrl+C) to stop.\n")

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Resilient LangGraph Agent.")
            break

        if user_input.strip().lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            result = run_agent(user_input)
        except Exception as exc:
            print(f"\n[Error] Unexpected failure handled safely: {exc}\n")
            continue

        print(
            f"\n[Status] safe={result['is_safe']} | "
            f"on_topic={result['is_on_topic']} | "
            f"retries={result['retry_count']}"
        )
        print(f"Agent:\n{result['final_response']}\n")


if __name__ == "__main__":
    main()
