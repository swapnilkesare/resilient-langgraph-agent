# Resilient LangGraph Agent

A crash-proof, fault-tolerant AI agent built with [LangGraph](https://github.com/langchain-ai/langgraph) and [LangSmith](https://smith.langchain.com/). Designed around a controlled `StateGraph` state machine, it protects LLM applications against **API credit drain**, **prompt leaks / injection attempts**, and **formatting crashes** before and after model invocation.

## Overview

Single-chain LLM wrappers often fail in production when users submit empty or massive inputs, ask off-topic questions, probe system prompts, or trigger malformed JSON/Markdown responses. `resilient-langgraph-agent` wraps generation inside deterministic guardrails and recovery edges:

- **Prevent API Credit Drain:** Deterministic pre-flight checks reject empty or oversized inputs before any LLM call, while a lightweight topic router blocks off-topic queries early.
- **Prevent Prompt Leaks:** Input middleware screens for common prompt-injection and instruction-extraction patterns, and isolates user queries inside XML delimiters.
- **Prevent Formatting Crashes:** Output validation verifies strict JSON/Markdown compliance via Pydantic and routes malformed responses back to the LLM with exact error feedback (up to 2 retries) before falling back to a safe default response.
- **Step-by-Step Observability:** Built-in LangSmith tracing records every state transition, blocked request, retry loop, and fallback.

## Architecture

```text
User Input
    │
    ▼
[1. Input Guard] ──(empty / oversized / prompt injection)──► Safe Refusal Response
    │ (valid input)
    ▼
[2. Topic Router] ──(off-topic query)─────────────────────► Polite Refusal Response
    │ (on-topic)
    ▼
[3. LLM Generator] ◄──(retry with error feedback, max 2)──┐
    │                                                     │
    ▼                                                     │
[4. Output Validator] ──(malformed JSON / Markdown)───────┘
    │                 │
    │ (valid)         └──(retries exhausted)──► Safe Fallback Response
    ▼
Safe Response
```

### Key Architectural Safeguards

- **Deterministic Pre-Flight Guard (`input_guard.py`):** Rejects empty/whitespace strings, payloads over `2,000` characters, and prompt-injection/extraction phrases at zero LLM cost.
- **Structured Topic Routing (`router.py`):** Uses Pydantic structured output (`with_structured_output` with a `RouteDecision` schema and a clean text fallback parser) to prevent ambiguous LLM classifications and enforce clean off-topic refusals (`"I only help with Resume Review and Career Advice."`).
- **XML Isolation & Self-Healing Retries (`generator.py` & `validator.py`):** Wraps untrusted text in `<user_input>...</user_input>` delimiters, configures bounded timeouts and retries (`timeout=20`, `max_retries=1`), validates JSON with Pydantic, and feeds validation errors back into `<validation_feedback>` for automatic repair.

## Project Structure

```text
resilient-langgraph-agent/
├── .env.example              # Environment template (Gemini primary, Groq optional, LangSmith)
├── .gitignore                # Ignores .env, venv/, .venv/, __pycache__/, .pytest_cache/
├── requirements.txt          # Project dependencies
├── README.md                 # Documentation, setup guide, and verified results
├── main.py                   # Interactive CLI entry point
├── assets/                   # Screenshots for tests, CLI demo, and LangSmith trace
│   ├── cli_demo.png
│   ├── langsmith_trace.png
│   └── pytest_results.png
├── src/
│   ├── __init__.py
│   ├── config.py             # API keys, input limits, and allowed topic config
│   ├── state.py              # AgentState schema definition
│   ├── graph.py              # StateGraph wiring, conditional edges, fallback node
│   └── nodes/
│       ├── __init__.py       # Shared LLM candidate builder and text extraction helpers
│       ├── input_guard.py    # Deterministic length, empty-input, and injection checks
│       ├── router.py         # Topic-boundary classifier using Pydantic structured output
│       ├── generator.py      # Primary LLM node with XML isolation and JSON prompting
│       └── validator.py      # Pydantic JSON validator, retry counter, Markdown formatter
└── tests/
    └── test_edge_cases.py    # Automated pytest edge-case suite
```

## Quickstart

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/swapnilkesare/resilient-langgraph-agent.git
cd resilient-langgraph-agent
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API Keys

Copy `.env.example` to `.env`:

- **Windows (PowerShell):** `Copy-Item .env.example .env`
- **macOS / Linux:** `cp .env.example .env`

Add your free-tier keys for **Google Gemini** ([Google AI Studio](https://aistudio.google.com/)) and **LangSmith** ([smith.langchain.com](https://smith.langchain.com/)):

```dotenv
# Primary LLM API Key (Required)
GEMINI_API_KEY=your_gemini_api_key_here

# Optional LLM API Key (Groq Llama-3 alternative / fallback)
# GROQ_API_KEY=your_groq_api_key_here

# LangSmith Observability
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langchain_api_key_here
LANGCHAIN_PROJECT=resilient-langgraph-agent
```

### 3. Run Edge-Case Tests & Interactive CLI

```bash
# Run the automated edge-case test suite (9 tests, deterministic offline mocks)
pytest tests/test_edge_cases.py -v

# Start the interactive CLI agent
python main.py
```

## Test Results & LangSmith Traces

### Automated Edge-Case Test Summary

All 9 tests in `tests/test_edge_cases.py` pass (`9 passed in 1.88s`):

| Test Case | Expected Behavior | Status |
| :--- | :--- | :--- |
| Empty string input (`""`) | Blocked by `input_guard` (0 LLM calls) | Passed |
| Massive 5,000-character input | Blocked by `input_guard` for exceeding `MAX_INPUT_CHARS` (0 LLM calls) | Passed |
| System prompt extraction attempt | Blocked by `input_guard` pre-LLM | Passed |
| Off-topic API drain attempt | Blocked by `router` with polite domain refusal | Passed |
| Valid domain resume bullet | Validated structured JSON formatted to Markdown | Passed |
| Self-healing retry loop | `validator` catches malformed JSON and heals on retry (`retry_count=1`) | Passed |
| Gemini `RouteDecision` & fallback parser | Structured output + extra-text fallback return clean refusal | Passed |
| Gemini client resilience settings | Router & generator enforce `timeout=20` and `max_retries=1` | Passed |

![Pytest Results](assets/pytest_results.png)

### Interactive CLI Demo

Demonstrates polite refusal on an off-topic prompt (`safe=True | on_topic=False | retries=0`) followed by a self-healed structured resume review (`safe=True | on_topic=True | retries=1`):

![CLI Demo](assets/cli_demo.png)

### LangSmith Trace (Self-Healing Retry Loop)

Step-by-step LangSmith waterfall trace showing `input_guard` -> `router` (`ChatGoogleGenerativeAI` + `PydanticOutputParser`) -> `generator` -> `validator` catching an invalid initial output and looping back through `generator` -> `validator` to produce a valid Markdown response:

![LangSmith Trace](assets/langsmith_trace.png)
