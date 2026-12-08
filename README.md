# Advisor Sensei

A conversational course advisor for Calvin University. A Python **MCP server** exposes search tools over the real Fall 2025 catalog (723 undergraduate sections), and a locally hosted LLM (Ollama, `qwen3:4b-instruct-2507`) decides which tools to call and turns the results into recommendations. Everything runs on your own machine.

> **Status:** v2.2 — model-driven tool calling with guardrails and an audit log. Still to come in v3: golden-set evaluation, hybrid retrieval, session memory.

## Layout

```
sensei/          the app
  mcp_service.py   MCP server: find_courses, find_sections_by_department,
                   get_section_details
  agent.py         agent loop + guardrails + terminal UI
  tools.py         MCP -> Ollama tool conversion, argument validation
  llm.py           Ollama /api/chat client
  audit.py         audit log (logs/audit.jsonl)
  conversation_logger.py  session transcript + 1-5 rating (logs/conversations.jsonl)
  paths.py         central file paths
data/            AY25FA25_Sections.json (course catalog)
tests/           pytest suite (46 tests, no live model needed)
scripts/         audit viewer, performance benchmark, conversation analysis
eval/v2_baseline/  v2 logs, evaluation report, benchmark results
docs/            original assignment, v2 report, screenshots
```

## Run it

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com).

```bash
uv sync
ollama pull qwen3:4b-instruct-2507-q4_K_M

uv run python -m sensei.agent                      # chat with the sensei
uv run python -m sensei.agent --model qwen3:4b --think   # thinking model (slow)
uv run python -m sensei.agent --debug              # ...showing tool calls under each reply
uv run python -m scripts.show_audit                # replay the last session, turn by turn
uv run pytest                                      # run the tests
uv run python -m scripts.performance_measurement   # benchmark the tools
uv run python -m scripts.analyze_conversations     # report on logged sessions
```

## Search

`find_courses` is still keyword search, with three upgrades: word stems (coding/code, courses/course), IDF weighting so rare words like *robotics* outweigh common ones like *learning*, and server-side synonyms (coding → programming, AI ↔ artificial intelligence) at half weight. Level words (intro, beginner) only nudge the ranking. Matches in a course title get a 1.5× bonus. Hybrid (embedding) search is planned for v3.

## Memory

Each past turn keeps a compact record of its tool calls and results (e.g. *Found 12 courses. Top: CS 108 Introduction to Computing (sections A, B); ...*), not just the final text. That lets the model resolve "that one," and stops it from learning, from its own transcript, to answer without searching. The last 4 turns are sent.

## How tool calling works

1. On startup the agent asks the MCP server for its tools (`list_tools`). Each tool's JSON Schema comes from the Python type hints and docstring, so **the docstrings are the model's instructions**.
2. Each turn, the model gets the conversation and the tool list, and either answers or asks for tool calls.
3. Every tool call passes the guardrails, runs on the MCP server, and the result goes back to the model. This loops until the model answers.

### Guardrails

| Guardrail | What it does |
|---|---|
| Allowlist | Only tools the MCP server listed can run |
| Argument validation | Required keys, no unknown keys, correct types, max 200-char strings |
| Duplicate calls | An identical call in the same turn reuses the earlier result |
| Tool budget | Max 5 tool calls per turn, then the model must answer |
| Error capture | A failing tool becomes an error message the model can recover from |
| Size caps | Tool results capped at 12,000 chars; user messages at 1,000 |
| Grounding check | Every course code in a reply must have appeared in a tool result this session; otherwise the reply is blocked, the model is told which courses failed and retries once, then a safe fallback |
| Thinking leaks | Reasoning that leaks into replies is stripped (kept in the audit log) |
| Text tool calls | A call the model prints as text (`find_courses("art")`, `find_courses "art"`, `<tool_call>` JSON) is parsed (offered tools only, plain values only) and run for real; any reply mentioning a tool name is blocked |
| Unsearched claims | "I couldn't find any..." or "try searching for..." is blocked unless a search actually ran this turn |
| Forced search | If the model still won't search after a correction, the agent runs `find_courses` itself on the student's content words (plus a small synonym map) and makes the model answer from those results |

### Audit log

`logs/audit.jsonl` records every user message, model reply (with latency and any thinking), tool call (args, status, result, latency), guardrail hit, and final answer, tagged by session and turn. View it with `python -m scripts.show_audit` (`--list`, `--session ID`, `--full`).

## v2 baseline

From `eval/v2_baseline/`: 11 logged conversations, average rating 3.5/5. Known failures, which v3 is meant to fix:

- **Hallucination:** invented a "Cellular Biology" course, then returned FIN 201 when asked about it
- **Retrieval:** word-overlap scoring matched "intro programming" to CORE 100 *Community and Commitments*
- **Routing:** tool calls were picked by keyword rules, not by the model (fixed in v2.2)
