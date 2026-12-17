# Resilient LangGraph Agent

A crash-proof, fault-tolerant AI agent template built with [LangGraph](https://github.com/langchain-ai/langgraph) and [LangSmith](https://smith.langchain.com/). Designed around a controlled `StateGraph` state machine, it protects LLM applications against **API credit drain**, **prompt leaks / injection attempts**, and **formatting crashes** before and after model invocation.

## Overview

Single-chain LLM wrappers often fail in production when users submit empty or massive inputs, ask off-topic questions, probe system prompts, or trigger malformed JSON/Markdown responses. `resilient-langgraph-agent` wraps generation inside deterministic guardrails and recovery edges:

- **Prevent API Credit Drain:** Deterministic pre-flight checks reject empty or oversized inputs before any LLM call, while a lightweight topic router blocks off-topic queries early.
- **Prevent Prompt Leaks:** Input middleware screens for common prompt-injection and instruction-extraction patterns prior to reaching the generator.
- **Prevent Formatting Crashes:** Output validation verifies strict JSON/Markdown compliance and routes malformed responses back to the LLM with exact error feedback (up to a bounded retry limit) before falling back to a safe default response.
- **Step-by-Step Observability:** Built-in LangSmith tracing records every state transition, blocked request, retry loop, and fallback.

## Workflow Architecture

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

## Project Structure

```text
resilient-langgraph-agent/
├── .env.example              # Environment template for Groq, Gemini, and LangSmith
├── .gitignore                # Ignores .env, __pycache__, virtual environments
├── requirements.txt          # Project dependencies
├── README.md                 # Project documentation
├── main.py                   # Interactive CLI entry point
├── src/
│   ├── __init__.py
│   ├── config.py             # API keys, input limits, and allowed topic config
│   ├── state.py              # AgentState schema definition
│   ├── graph.py              # StateGraph wiring, conditional edges, fallback node
│   └── nodes/
│       ├── __init__.py
│       ├── input_guard.py    # Deterministic length, empty-input, and injection checks
│       ├── router.py         # Topic-boundary classifier
│       ├── generator.py      # Primary LLM node with structured output
│       └── validator.py      # JSON/Markdown validator and retry router
└── tests/
    └── test_edge_cases.py    # Automated pytest edge-case suite
```

## Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/swapnilkesare/resilient-langgraph-agent.git
cd resilient-langgraph-agent
```

### 2. Create & Activate a Python Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Free API Keys

Create a `.env` file from the template:

- **Windows (PowerShell):** `Copy-Item .env.example .env`
- **macOS / Linux:** `cp .env.example .env`

Obtain free-tier API keys and populate `.env`:

| Variable | Where to Get It | Purpose |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | [GroqCloud Console](https://console.groq.com/) (free tier) | Fast open-weight LLM inference (e.g., routing / generation) |
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com/) (free tier) | Gemini LLM generation / structured output |
| `LANGCHAIN_TRACING_V2` | Set to `true` | Enables LangSmith tracing |
| `LANGCHAIN_API_KEY` | [LangSmith](https://smith.langchain.com/) (free tier, optional) | Authenticates trace uploads |
| `LANGCHAIN_PROJECT` | Default: `resilient-langgraph-agent` | Groups traces under one LangSmith project |

Example `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here

# LangSmith Observability
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langchain_api_key_here
LANGCHAIN_PROJECT=resilient-langgraph-agent
```

### 5. Run the Agent & Tests (Once Implemented)

```bash
# Run interactive CLI
python main.py

# Run edge-case test suite
pytest
```

## Test Results & LangSmith Traces

> _Placeholder: Populate this section once the agent nodes are implemented and verified._

### Automated Edge-Case Test Summary

| Test Case | Expected Behavior | Status |
| :--- | :--- | :--- |
| Empty / whitespace input | Blocked by `input_guard` (0 LLM calls) | _Pending_ |
| Oversized input (exceeds limit) | Blocked by `input_guard` (0 LLM calls) | _Pending_ |
| Prompt-injection / leak attempt | Blocked by `input_guard` (0 LLM calls) | _Pending_ |
| Off-topic request | Routed by `router` to polite refusal | _Pending_ |
| Malformed JSON / Markdown output | Caught by `validator`, healed via retry loop | _Pending_ |
| Repeated validation failure | Safe fallback response returned without crash | _Pending_ |

### LangSmith Trace Links & Screenshots

- **Blocked Input Trace:** `<!-- Add LangSmith run URL or screenshot here -->`
- **Off-Topic Routing Trace:** `<!-- Add LangSmith run URL or screenshot here -->`
- **Self-Healing Retry Loop Trace:** `<!-- Add LangSmith run URL or screenshot here -->`
