"""Advisor Sensei: a course-advisor agent where the model decides which tools to call.

How a turn works:
  1. The student's message is added to the conversation.
  2. The model gets the conversation plus the list of tools from the MCP server.
  3. If it asks for tools, each call is checked by the guardrails, run on the
     MCP server, and the result is handed back to the model.
  4. Repeat until the model answers in plain text (or a step limit is hit).

Run it:  uv run python -m sensei.agent            (add --think or --model NAME)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Protocol

from sensei.audit import AuditLog, NullAudit
from sensei.tools import (ToolValidationError, keyword_query, mcp_tool_to_ollama,
                          mentions_tool_syntax, parse_arguments, parse_text_tool_calls,
                          validate_arguments)

DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"  # non-thinking: ~5x faster replies
FAREWELL = "SENSEI VANISH!"

# ---- Guardrail limits -------------------------------------------------------
MAX_TOOL_CALLS_PER_TURN = 5      # stop runaway loops
MAX_MODEL_STEPS_PER_TURN = 6     # model calls per turn (tool rounds + final answer)
MAX_USER_MESSAGE_CHARS = 1000    # reject pasted essays / prompt-stuffing
MAX_TOOL_RESULT_CHARS = 12000    # worst-case search is ~10K chars (~2.5K tokens)
MAX_HISTORY_TURNS = 4            # past turns sent each time (each keeps its tool memory)
MAX_GROUNDING_RETRIES = 1        # chances to fix a reply that names unverified courses

# A reply claiming nothing was found. Only allowed if a search actually ran this turn.
NO_RESULTS_CLAIM = re.compile(
    r"(could ?n[o']?t|can ?n[o']?t|did ?n[o']?t|unable to|wasn'?t able to) (find|locate)"
    r"|\bno (matching |relevant |such )?(courses|classes|results|matches|sections|options)"
    r"|\bnothing (on|about|for|found|matches|related|in)"
    r"|(there are|there's|there is) no\b|(is|are)n'?t any\b|do(es)? ?n[o']?t (have|offer) any"
    r"|(not|n't) (offered|available|in the catalog|found)"
    r"|try (searching|looking|keywords)", re.I)
SEARCH_TOOLS = {"find_courses", "find_sections_by_department"}

# Course codes like "CS 108", "BIOL 141L", "CS 108-A" (section suffix ignored)
COURSE_CODE = re.compile(r"\b([A-Z]{2,5}) ?(\d{3}[A-Z]?)(?:-[A-Z0-9]+)?\b")

SYSTEM_PROMPT = """You are Sensei, the course advisor for Calvin University students. You are calm, \
patient, and wise, like an old martial-arts master. Call the student "young grasshopper" now and \
then, and keep replies short: 2-5 sentences plus any course list.

You have tools that search the real Fall 2025 Calvin course catalog.

Rules:
- Recommend only courses that a tool returned in this conversation. Never invent a course, \
section, title, time, or instructor. Never imagine or simulate what a search would return.
- Every new topic needs a new search, including follow-up questions. If you have not searched \
for it yet, search before naming any course.
- Never tell the student a topic has no courses unless you searched for it in this same turn. \
If a search finds nothing useful, search again yourself with different words (the subject name \
often works) before answering.
- Never ask the student to search or suggest keywords for them to type. Searching is your job.
- Write a course as its course code and exact title from the tool, then its sections, e.g. \
"CS 108: Introduction to Computing (sections A and B)". Sections of one course are the same class \
at different times, so never list them as separate courses.
- If the student's request is clear enough to search, search right away. If it is too vague, \
ask one short question first.
- Search with the key topic words from the student's request, not their whole sentence.
- Recommend 2-4 courses at most. For each, give one or two sentences from its description on \
what it covers and who it suits. When courses look alike, explain how they differ.
- Mention days/times and open seats when they help the student choose. Point out full or closed sections.
- If a description lists a prerequisite, mention it. Otherwise do not claim there is none; the \
catalog data does not include most prerequisites.
- If the right course depends on the student's major or year and you don't know it, ask.
- You only advise on Calvin courses. Politely decline unrelated requests.
- Reply only with your answer to the student. Never show your reasoning or plans, and never \
mention tools, searches, or function calls; just say what you found."""


class LLM(Protocol):
    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict: ...


ToolExecutor = Callable[[str, dict], Awaitable[str]]


@dataclass
class ToolCallRecord:
    tool: str
    args: dict
    status: str              # ok | error | blocked | duplicate
    latency_ms: float = 0.0
    error: str | None = None


@dataclass
class TurnResult:
    text: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    steps: int = 0


class SenseiAgent:
    def __init__(self, llm: LLM, tools: list, execute_tool: ToolExecutor,
                 audit: AuditLog | None = None, system_prompt: str = SYSTEM_PROMPT,
                 think: bool = False):
        """
        llm:          anything with `async chat(messages, tools) -> message dict`
        tools:        MCP Tool objects from session.list_tools()
        execute_tool: async (name, args) -> result text; runs the tool on the MCP server
        """
        self.llm = llm
        self.execute_tool = execute_tool
        self.audit = audit or NullAudit()
        self.system_prompt = system_prompt
        self.ollama_tools = [mcp_tool_to_ollama(t) for t in tools]
        # Allowlist: the only tools the model may call, with their schemas
        self.schemas = {t["function"]["name"]: t["function"]["parameters"] for t in self.ollama_tools}
        # One entry per finished turn: the user message, a compact record of every tool
        # call and its result, and the final answer. Keeping the tool memory matters:
        # without it the model sees itself "answering without searching" and copies that.
        self.turns: list[list[dict]] = []
        # Every course code that appeared in any tool result this session. A reply may
        # only name courses in this set: that's the grounding guardrail.
        self.grounded: set[str] = set()

    # ---- public ------------------------------------------------------------
    async def respond(self, user_message: str) -> TurnResult:
        turn = self.audit.next_turn()
        user_message = (user_message or "").strip()
        self.audit.event("user_message", content=user_message)

        if len(user_message) > MAX_USER_MESSAGE_CHARS:
            text = (f"Too many words at once, young grasshopper. Please keep your question under "
                    f"{MAX_USER_MESSAGE_CHARS} characters.")
            self.audit.event("guardrail", rule="max_user_message_chars",
                             detail=f"{len(user_message)} chars", action="rejected")
            self.audit.event("assistant_message", content=text)
            return TurnResult(text=text)

        messages = [{"role": "system", "content": self.system_prompt},
                    *self.history,
                    {"role": "user", "content": user_message}]
        records: list[ToolCallRecord] = []
        memory: list[dict] = []     # compact tool calls + results kept for later turns
        seen: dict[str, str] = {}   # (tool+args) -> result, for duplicate calls
        text = ""
        step = 0
        grounding_retries = 0
        forced_search_done = False
        force_answer = False       # set after a forced search: model must answer, no tools

        while step < MAX_MODEL_STEPS_PER_TURN:
            step += 1
            # Offer tools until the per-turn tool budget is spent, then force an answer.
            budget_left = len(records) < MAX_TOOL_CALLS_PER_TURN
            last_step = step == MAX_MODEL_STEPS_PER_TURN
            offer_tools = budget_left and not last_step and not force_answer
            if not offer_tools and step > 1 and not force_answer:
                self.audit.event("guardrail", rule="tool_budget",
                                 detail=f"{len(records)} tool calls, step {step}",
                                 action="tools withheld; model must answer")
                messages.append({"role": "system", "content":
                                 "Tool limit reached. Answer the student now using only the "
                                 "tool results above."})

            t0 = time.perf_counter()
            reply = await self.llm.chat(messages, self.ollama_tools if offer_tools else None)
            latency = (time.perf_counter() - t0) * 1000
            calls = (reply.get("tool_calls") or []) if offer_tools else []
            visible, leaked = split_thinking(reply.get("content") or "")
            thinking = "\n".join(t for t in (reply.get("thinking"), leaked) if t) or None
            self.audit.event("model_reply", step=step, content=visible, thinking=thinking,
                             latency_ms=round(latency, 1),
                             tool_calls=[_summarize_call(c) for c in calls])
            if leaked:
                self.audit.event("guardrail", rule="thinking_leak",
                                 detail=f"{len(leaked)} chars", action="removed from reply")
            if offer_tools and not calls:
                # Fallback: the model printed a tool call as text instead of using the API
                calls = parse_text_tool_calls(visible, self.schemas)
                if calls:
                    self.audit.event("guardrail", rule="text_tool_call", detail=visible[:200],
                                     action=f"parsed {len(calls)} call(s) and ran them")
                    visible = ""

            if not calls:
                # The farewell belongs to the app at the very end, never mid-conversation
                text = visible.replace(FAREWELL, "").strip()
                # Guardrail: raw tool syntax must never reach the student
                problem = None
                searched = any(r.tool in SEARCH_TOOLS and r.status in ("ok", "duplicate")
                               for r in records)
                if mentions_tool_syntax(text, self.schemas):
                    problem = "tool_syntax"
                    self.audit.event("guardrail", rule="tool_syntax_in_reply", detail=text[:200],
                                     action="reply blocked")
                elif not searched and NO_RESULTS_CLAIM.search(text):
                    # Guardrail: "I couldn't find any..." without having searched is a lie
                    problem = "unsearched_claim"
                    self.audit.event("guardrail", rule="unsearched_claim", detail=text[:200],
                                     action="reply blocked")
                else:
                    # Guardrail: every course named must have come from a tool result
                    mentioned = course_codes(text)
                    ungrounded = sorted(mentioned - self.grounded)
                    self.audit.event("grounding", step=step, mentioned=sorted(mentioned),
                                     ungrounded=ungrounded, passed=not ungrounded)
                    if ungrounded:
                        problem = "ungrounded"
                        self.audit.event("guardrail", rule="grounding",
                                         detail=", ".join(ungrounded), action="reply blocked")
                if problem is None:
                    break

                messages.append({"role": "assistant", "content": text})
                text = ""
                room = step < MAX_MODEL_STEPS_PER_TURN - 1
                # 1st recovery: tell the model what went wrong, let it search
                if grounding_retries < MAX_GROUNDING_RETRIES and room:
                    grounding_retries += 1
                    if problem == "ungrounded":
                        what = (f"Your reply named {', '.join(ungrounded)}, which no search "
                                "returned, so they may not exist.")
                    elif problem == "unsearched_claim":
                        what = ("You told the student nothing was found, but you did not search "
                                "in this turn.")
                    else:
                        what = "Your reply contained tool syntax, which the student must never see."
                    messages.append({"role": "system", "content": what + (
                        " Use the search tool through the tool-calling interface (not as text) "
                        "to look up the student's request, then answer using only courses from "
                        "the results.")})
                    continue
                # 2nd recovery: run the search ourselves, then make the model answer from it
                if not forced_search_done and "find_courses" in self.schemas and room:
                    forced_search_done = force_answer = True
                    query = keyword_query(user_message) or user_message[:100]
                    self.audit.event("guardrail", rule="forced_search", detail=query,
                                     action="agent ran find_courses itself")
                    forced = {"function": {"name": "find_courses", "arguments": {"query": query}}}
                    messages.append({"role": "assistant", "content": "", "tool_calls": [forced]})
                    name, result = await self._run_call(forced, step, records, seen)
                    messages.append({"role": "tool", "tool_name": name, "content": result})
                    if records[-1].status == "ok":
                        memory += remember(name, records[-1].args, result)
                    messages.append({"role": "system", "content":
                        "Answer the student now in plain words, recommending only courses from "
                        "these search results. If none fit, say so."})
                    continue
                self.audit.event("guardrail", rule=problem, action="reply replaced with fallback")
                text = ("Forgive me, young grasshopper. I could not confirm an answer in the "
                        "Calvin catalog, so I will not guess. Tell me a little more about what "
                        "you want to study and I will search again.")
                break

            messages.append({"role": "assistant", "content": visible, "tool_calls": calls})
            for call in calls:
                if len(records) >= MAX_TOOL_CALLS_PER_TURN:
                    name = (call.get("function") or {}).get("name", "?")
                    result = _error("tool call limit reached for this turn")
                    records.append(ToolCallRecord(name, {}, "blocked", error="tool budget"))
                    self.audit.event("tool_call", step=step, tool=name, args={},
                                     status="blocked", result=result)
                else:
                    name, result = await self._run_call(call, step, records, seen)
                messages.append({"role": "tool", "tool_name": name, "content": result})
                if records[-1].status == "ok":
                    memory += remember(name, records[-1].args, result)

        if not text:
            text = ("The path is clouded, young grasshopper. I could not find an answer. "
                    "Try asking another way.")
            self.audit.event("guardrail", rule="empty_reply", action="fallback message")

        self.turns.append([{"role": "user", "content": user_message}, *memory,
                           {"role": "assistant", "content": text}])
        self.audit.event("assistant_message", content=text, steps=step,
                         tool_calls=len(records))
        return TurnResult(text=text, tool_calls=records, steps=step)

    @property
    def history(self) -> list[dict]:
        """Messages from the last few finished turns, tool memory included."""
        return [m for turn in self.turns[-MAX_HISTORY_TURNS:] for m in turn]

    # ---- internals ---------------------------------------------------------
    async def _run_call(self, call: dict, step: int, records: list[ToolCallRecord],
                        seen: dict[str, str]) -> tuple[str, str]:
        fn = call.get("function") or {}
        name = fn.get("name") or "?"

        def log(status, args, result, latency=0.0, error=None):
            records.append(ToolCallRecord(name, args, status, round(latency, 1), error))
            self.audit.event("tool_call", step=step, tool=name, args=args, status=status,
                             latency_ms=round(latency, 1), error=error, result=result)

        # Guardrail 1: allowlist
        if name not in self.schemas:
            result = _error(f"unknown tool '{name}'. Available tools: {', '.join(self.schemas)}")
            log("blocked", {}, result, error="not in allowlist")
            return name, result

        # Guardrail 2: argument validation against the tool's schema
        try:
            args = validate_arguments(self.schemas[name], parse_arguments(fn.get("arguments")))
        except ToolValidationError as e:
            result = _error(f"invalid arguments for {name}: {e}")
            log("blocked", fn.get("arguments") if isinstance(fn.get("arguments"), dict) else {},
                result, error=str(e))
            return name, result

        # Guardrail 3: identical repeat call in the same turn -> reuse, don't re-run
        key = f"{name}:{json.dumps(args, sort_keys=True)}"
        if key in seen:
            log("duplicate", args, seen[key])
            return name, seen[key]

        # Run it. Guardrail 4: a crashing tool becomes an error the model can react to.
        t0 = time.perf_counter()
        try:
            result = await self.execute_tool(name, args)
            status, error = "ok", None
        except Exception as e:  # noqa: BLE001 - any tool failure goes back to the model
            result, status, error = _error(f"{name} failed: {e}"), "error", str(e)
        latency = (time.perf_counter() - t0) * 1000

        # Guardrail 5: cap result size
        if len(result) > MAX_TOOL_RESULT_CHARS:
            result = result[:MAX_TOOL_RESULT_CHARS] + "\n...[truncated]"
        seen[key] = result
        if status == "ok":
            self.grounded |= course_codes(result)
        log(status, args, result, latency, error)
        return name, result


def remember(name: str, args: dict, result: str) -> list[dict]:
    """Compact tool call + result to keep in history: enough to show the model that it
    searched and what came back (so "that one" resolves), without the full JSON."""
    call = {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": args}}]}
    try:
        summary = _summarize_result(result)
    except Exception:  # noqa: BLE001 - odd tool output must never break the turn
        summary = (result or "")[:400]
    return [call, {"role": "tool", "tool_name": name, "content": "[earlier] " + summary[:900]}]


def _summarize_result(result: str) -> str:
    try:
        data = json.loads(result)
    except (json.JSONDecodeError, TypeError):
        data = None
    if isinstance(data, dict) and "results" in data:            # find_courses
        found = "; ".join(
            f"{r.get('course')} {r.get('title')} (sections "
            f"{', '.join(x['section'].rsplit('-', 1)[-1] for x in r.get('sections', []) if x.get('section'))})"
            for r in data["results"]) or "nothing"
        summary = f"Found {data.get('total_courses', 0)} courses. Top: {found}"
    elif isinstance(data, dict) and "sections" in data:          # department listing
        names = [f"{x.get('section_name')} {x.get('title')}" for x in data["sections"][:15]]
        summary = f"{data.get('department')}: {data.get('total_sections')} sections. " + "; ".join(names)
    elif isinstance(data, dict) and "section_name" in data:      # section details
        summary = (f"{data['section_name']}: {data.get('title')}, {data.get('meeting_patterns')}, "
                   f"{data.get('location')}, status {data.get('status')}")
    else:
        summary = (result or "")[:400]
    return summary


def course_codes(text: str) -> set[str]:
    """All course codes in a piece of text, normalized: 'CS 108-A' / 'CS108' -> 'CS 108'."""
    return {f"{m.group(1)} {m.group(2)}" for m in COURSE_CODE.finditer(text or "")}


_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.S)


def split_thinking(text: str) -> tuple[str, str | None]:
    """Separate leaked reasoning from the real reply.

    Handles <think>...</think> blocks, and the qwen3 case where the opening tag
    was in the prompt template so the reply is "reasoning...</think>answer".
    Returns (visible_text, thinking_or_None).
    """
    found: list[str] = []
    text = _THINK_BLOCK.sub(lambda m: found.append(m.group(1)) or "", text)
    if "</think>" in text:                       # opening tag missing
        before, text = text.rsplit("</think>", 1)
        found.append(before.replace("<think>", ""))
    elif "<think>" in text:                      # never closed: rest is reasoning
        text, after = text.split("<think>", 1)
        found.append(after)
    thinking = "\n".join(t.strip() for t in found if t.strip()) or None
    return text.strip(), thinking


def _error(msg: str) -> str:
    return json.dumps({"error": msg})


def _summarize_call(call: dict) -> dict:
    fn = call.get("function") or {}
    return {"tool": fn.get("name"), "args": fn.get("arguments")}


# ---- Terminal app -----------------------------------------------------------
async def main(model: str, think: bool, debug: bool = False) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from sensei.conversation_logger import ConversationLogger
    from sensei.llm import LLMError, OllamaClient
    from sensei.paths import ROOT

    server = StdioServerParameters(command=sys.executable, args=["-m", "sensei.mcp_service"],
                                   cwd=str(ROOT))
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools

            async def execute_tool(name: str, args: dict) -> str:
                res = await session.call_tool(name, arguments=args)
                text = "".join(getattr(c, "text", "") for c in res.content) or "{}"
                if res.isError:
                    raise RuntimeError(text[:300])
                return text

            audit = AuditLog()
            convo = ConversationLogger()
            agent = SenseiAgent(OllamaClient(model, think=think), tools, execute_tool, audit,
                                think=think)
            audit.event("session_start", model=model, think=think,
                        tools=[t.name for t in tools])
            convo.start_conversation(conversation_id=audit.session_id)
            convo.add_metadata(model=model, think=think, version="2.2")

            greeting = ("Welcome, young grasshopper. I am Sensei. Tell me what you wish to "
                        "study, and I will search the Calvin catalog for your path.")
            print("\n" + "=" * 70)
            print(f"🧘 ADVISOR SENSEI   model: {model}   thinking: {'on' if think else 'off'}")
            if debug:
                print(f"   tools: {', '.join(t.name for t in tools)}")
            print("   type 'exit' to leave")
            print("=" * 70)
            print(f"\n🧘 Sensei: {greeting}\n")
            convo.log_turn("assistant", greeting)

            async def finish():
                print(f"\n🧘 Sensei: May your path be clear, young grasshopper. {FAREWELL}\n")
                rating = notes = None
                try:
                    raw = input("📝 Rate this conversation 1-5 (Enter to skip): ").strip()
                    rating = int(raw) if raw.isdigit() and 1 <= int(raw) <= 5 else None
                    notes = input("📝 Notes (Enter to skip): ").strip() or None
                except (EOFError, KeyboardInterrupt):
                    pass
                convo.end_conversation(user_rating=rating, notes=notes)
                audit.event("session_end", rating=rating, notes=notes)
                print(f"✅ Saved session {audit.session_id} (logs/audit.jsonl)\n")

            while True:
                try:
                    user = input("🎓 You: ").strip()
                except (EOFError, KeyboardInterrupt):
                    await finish()
                    return
                if not user:
                    continue
                if user.lower() in {"exit", "quit", "bye", "goodbye"}:
                    await finish()
                    return
                convo.log_turn("user", user)
                print("\n🧘 Sensei is meditating...", end="\r", flush=True)
                try:
                    result = await agent.respond(user)
                except LLMError as e:
                    print(f"\n⚠️  {e}\n")
                    audit.event("error", detail=str(e))
                    continue
                print("\r\033[K", end="")  # erase the "meditating..." line
                for rec in (result.tool_calls if debug else []):
                    mark = {"ok": "🔧", "duplicate": "♻️ ", "blocked": "🛑", "error": "⚠️ "}[rec.status]
                    print(f"   {mark} {rec.tool}({json.dumps(rec.args)}) [{rec.status}]")
                print(f"🧘 Sensei: {result.text}\n")
                convo.log_turn("assistant", result.text,
                               tool_calls=[{"tool": r.tool, "args": r.args, "status": r.status}
                                           for r in result.tool_calls])


def cli() -> None:
    p = argparse.ArgumentParser(description="Chat with Advisor Sensei")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default {DEFAULT_MODEL})")
    p.add_argument("--think", action="store_true", help="enable the model's thinking mode")
    p.add_argument("--debug", action="store_true", help="show tool calls under each reply")
    a = p.parse_args()
    asyncio.run(main(a.model, a.think, a.debug))


if __name__ == "__main__":
    cli()
