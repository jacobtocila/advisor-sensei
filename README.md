# Advisor Sensei

A conversational course advisor for Calvin University. A Python **MCP server** exposes search tools over the real Fall 2025 catalog (1,020 sections), and a locally hosted LLM (Ollama) turns the results into recommendations.

> **Status:** v2 (original class project, reorganized). v3 is in progress: hybrid retrieval, grounding checks against hallucinated courses, session memory, and a golden-set evaluation.

## Layout

```
sensei/          the app
  mcp_service.py   MCP server: find_courses, find_sections_by_department,
                   get_section_details, get_conversation_context
  agent.py         Ollama chat agent + MCP client (terminal UI)
  conversation_logger.py  logs each session + 1-5 rating to logs/
  paths.py         central file paths
data/            AY25FA25_Sections.json (course catalog)
tests/           pytest suite (20 tests)
scripts/         performance benchmark, conversation analysis
eval/v2_baseline/  v2 logs, evaluation report, benchmark results
docs/            original assignment, v2 report, screenshots
```

## Run it

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com).

```bash
uv sync
ollama pull gemma3:1b-it-qat

uv run python -m sensei.agent                      # chat with the sensei
uv run pytest                                      # run the tests
uv run python -m scripts.performance_measurement   # benchmark the tools
uv run python -m scripts.analyze_conversations     # report on logged sessions
```

## v2 baseline

From `eval/v2_baseline/`: 11 logged conversations, average rating 3.5/5. Known failures, which v3 is meant to fix:

- **Hallucination:** invented a "Cellular Biology" course, then returned FIN 201 when asked about it
- **Retrieval:** word-overlap scoring matched "intro programming" to CORE 100 *Community and Commitments*
- **Routing:** tool calls are picked by keyword rules in `agent.py`, not by the model
