"""Unit tests for the agent loop and guardrails.

These use a FakeLLM that returns scripted replies, so they test OUR code
(loop, allowlist, validation, limits, audit log) deterministically and in
milliseconds. How good the real model's answers are is a different question,
measured by the golden eval set, not here.
"""
import asyncio
import json

import pytest

from sensei import agent as agent_mod
from sensei.agent import SenseiAgent, course_codes, remember, split_thinking
from sensei.audit import AuditLog
from sensei.mcp_service import mcp
from sensei.tools import (ToolValidationError, mcp_tool_to_ollama, parse_arguments,
                          parse_text_tool_calls, validate_arguments)


# ---- fakes -----------------------------------------------------------------
def call(name, **args):
    return {"function": {"name": name, "arguments": args}}


def say(text):
    return {"role": "assistant", "content": text}


def use(*calls):
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


class FakeLLM:
    """Returns scripted replies in order and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    async def chat(self, messages, tools=None):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools})
        return self.replies.pop(0) if self.replies else say("")


class FakeTools:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on or set()

    async def __call__(self, name, args):
        self.calls.append((name, args))
        if name in self.fail_on:
            raise RuntimeError("database on fire")
        return json.dumps({"tool": name, "args": args, "results": ["CS 108-A"]})


@pytest.fixture(scope="module")
def mcp_tools():
    return asyncio.run(mcp.list_tools())


def make(mcp_tools, *replies, audit=None, fail_on=None):
    llm, tools = FakeLLM(*replies), FakeTools(fail_on)
    return SenseiAgent(llm, mcp_tools, tools, audit=audit), llm, tools


def run(agent, msg):
    return asyncio.run(agent.respond(msg))


# ---- MCP -> Ollama conversion ------------------------------------------------
class TestToolConversion:
    def test_exposes_exactly_three_tools(self, mcp_tools):
        assert sorted(t.name for t in mcp_tools) == [
            "find_courses", "find_sections_by_department", "get_section_details"]

    def test_ollama_format(self, mcp_tools):
        t = mcp_tool_to_ollama(next(t for t in mcp_tools if t.name == "find_courses"))
        assert t["type"] == "function"
        fn = t["function"]
        assert fn["name"] == "find_courses"
        assert "Calvin" in fn["description"]
        assert fn["parameters"]["required"] == ["query"]
        assert fn["parameters"]["properties"]["query"] == {"type": "string"}


# ---- argument validation -----------------------------------------------------
SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}


class TestValidation:
    def test_valid_args_are_stripped(self):
        assert validate_arguments(SCHEMA, {"query": "  biology "}) == {"query": "biology"}

    @pytest.mark.parametrize("args, msg", [
        ({}, "missing"),
        ({"query": "x", "limit": 5}, "unknown"),
        ({"query": 42}, "must be string"),
        ({"query": "   "}, "cannot be empty"),
        ({"query": "a" * 500}, "too long"),
    ])
    def test_bad_args_rejected(self, args, msg):
        with pytest.raises(ToolValidationError, match=msg):
            validate_arguments(SCHEMA, args)

    def test_arguments_as_json_string(self):
        assert parse_arguments('{"query": "art"}') == {"query": "art"}

    def test_garbage_arguments(self):
        with pytest.raises(ToolValidationError):
            parse_arguments("{not json")


# ---- agent loop --------------------------------------------------------------
class TestAgentLoop:
    def test_plain_answer_no_tools(self, mcp_tools):
        agent, llm, tools = make(mcp_tools, say("What do you wish to study?"))
        r = run(agent, "hi")
        assert r.text == "What do you wish to study?"
        assert tools.calls == [] and r.steps == 1
        assert llm.requests[0]["tools"]  # tools were offered

    def test_tool_call_then_answer(self, mcp_tools):
        agent, llm, tools = make(mcp_tools,
                                 use(call("find_courses", query="intro programming")),
                                 say("Try CS 108-A: Introduction to Computing."))
        r = run(agent, "I want to learn to code")
        assert tools.calls == [("find_courses", {"query": "intro programming"})]
        assert r.text.startswith("Try CS 108-A") and r.steps == 2
        second = llm.requests[1]["messages"]
        assert second[-2]["role"] == "assistant" and second[-2]["tool_calls"]
        assert second[-1]["role"] == "tool" and "CS 108-A" in second[-1]["content"]

    def test_model_can_chain_tools(self, mcp_tools):
        agent, _, tools = make(mcp_tools,
                               use(call("find_courses", query="biology")),
                               use(call("get_section_details", section_name="BIOL 161-A")),
                               say("BIOL 161-A meets MWF."))
        r = run(agent, "biology class times?")
        assert [c[0] for c in tools.calls] == ["find_courses", "get_section_details"]
        assert r.steps == 3

    def test_history_keeps_compact_tool_memory(self, mcp_tools):
        """Past turns keep a compact record of searches, so the model sees itself searching."""
        agent, llm, _ = make_real(mcp_tools, use(call("find_courses", query="code")),
                                  say("CS 108 is your start."), say("You're welcome."))
        run(agent, "coding?")
        run(agent, "thanks")
        roles = [m["role"] for m in agent.turns[0]]
        assert roles == ["user", "assistant", "tool", "assistant"]
        memory = agent.turns[0][2]["content"]
        assert memory.startswith("[earlier] Found") and "CS 108 Introduction to Computing" in memory
        assert len(memory) < 1000                               # compact, not the full JSON
        sent = llm.requests[-1]["messages"]
        assert any(m["role"] == "tool" and "[earlier]" in m["content"] for m in sent)

    def test_history_window_never_orphans_tool_messages(self, mcp_tools):
        replies = []
        for i in range(6):
            replies += [use(call("find_courses", query=f"topic{i}")), say(f"answer {i}")]
        agent, _, _ = make_real(mcp_tools, *replies)
        for i in range(6):
            run(agent, f"question {i}")
        h = agent.history
        assert h[0]["role"] == "user" and h[0]["content"] == "question 2"   # last 4 turns
        assert sum(m["role"] == "user" for m in h) == agent_mod.MAX_HISTORY_TURNS


# ---- guardrails --------------------------------------------------------------
class TestGuardrails:
    def test_unknown_tool_blocked(self, mcp_tools):
        agent, llm, tools = make(mcp_tools, use(call("delete_database")), say("Sorry."))
        r = run(agent, "do it")
        assert tools.calls == []
        assert r.tool_calls[0].status == "blocked"
        assert "unknown tool" in llm.requests[1]["messages"][-1]["content"]

    def test_get_conversation_context_is_gone(self, mcp_tools):
        agent, _, tools = make(mcp_tools, use(call("get_conversation_context",
                                                   current_topic="x")), say("ok"))
        r = run(agent, "x")
        assert r.tool_calls[0].status == "blocked" and tools.calls == []

    def test_invalid_args_blocked_and_model_told(self, mcp_tools):
        agent, llm, tools = make(mcp_tools, use(call("find_courses", q="art")),
                                 use(call("find_courses", query="art")), say("Art!"))
        r = run(agent, "art")
        assert [c.status for c in r.tool_calls] == ["blocked", "ok"]
        assert tools.calls == [("find_courses", {"query": "art"})]
        assert "invalid arguments" in llm.requests[1]["messages"][-1]["content"]

    def test_tool_crash_becomes_error_for_model(self, mcp_tools):
        agent, llm, _ = make(mcp_tools, use(call("find_courses", query="art")),
                             say("The catalog is resting."), fail_on={"find_courses"})
        r = run(agent, "art")
        assert r.tool_calls[0].status == "error"
        assert "database on fire" in llm.requests[1]["messages"][-1]["content"]
        assert r.text == "The catalog is resting."

    def test_duplicate_call_not_rerun(self, mcp_tools):
        agent, _, tools = make(mcp_tools, use(call("find_courses", query="art")),
                               use(call("find_courses", query="art")), say("done"))
        r = run(agent, "art")
        assert len(tools.calls) == 1
        assert [c.status for c in r.tool_calls] == ["ok", "duplicate"]

    def test_tool_budget_forces_answer(self, mcp_tools):
        loops = [use(call("find_courses", query=f"topic {i}")) for i in range(10)]
        agent, llm, tools = make(mcp_tools, *loops)
        llm.replies.insert(agent_mod.MAX_TOOL_CALLS_PER_TURN, say("Here is what I found."))
        r = run(agent, "everything")
        assert len(tools.calls) == agent_mod.MAX_TOOL_CALLS_PER_TURN
        assert llm.requests[-1]["tools"] is None       # tools withheld on the final step
        assert r.text == "Here is what I found."

    def test_many_calls_in_one_reply_capped(self, mcp_tools):
        burst = use(*[call("find_courses", query=f"t{i}") for i in range(8)])
        agent, _, tools = make(mcp_tools, burst, say("ok"))
        r = run(agent, "go")
        assert len(tools.calls) == agent_mod.MAX_TOOL_CALLS_PER_TURN
        assert sum(c.status == "blocked" for c in r.tool_calls) == 3

    def test_long_user_message_rejected_without_model_call(self, mcp_tools):
        agent, llm, _ = make(mcp_tools, say("never sent"))
        r = run(agent, "a" * (agent_mod.MAX_USER_MESSAGE_CHARS + 1))
        assert llm.requests == [] and "grasshopper" in r.text

    def test_large_tool_result_truncated(self, mcp_tools):
        agent, llm, _ = make(mcp_tools, use(call("find_courses", query="x")), say("ok"))

        async def huge(name, args):
            return "x" * 50_000
        agent.execute_tool = huge
        run(agent, "x")
        sent = llm.requests[1]["messages"][-1]["content"]
        assert len(sent) <= agent_mod.MAX_TOOL_RESULT_CHARS + 20 and sent.endswith("[truncated]")

    def test_empty_model_reply_gets_fallback(self, mcp_tools):
        agent, _, _ = make(mcp_tools, say("   "))
        assert "clouded" in run(agent, "hello").text

    def test_system_prompt_keeps_persona(self):
        assert "young grasshopper" in agent_mod.SYSTEM_PROMPT
        assert "Never invent" in agent_mod.SYSTEM_PROMPT
        assert "SENSEI VANISH" not in agent_mod.SYSTEM_PROMPT  # app says it at exit only

    def test_farewell_stripped_from_normal_replies(self, mcp_tools):
        agent, _, _ = make(mcp_tools, use(call("find_courses", query="programming")),
                           say("Try CS 108.\n\nSENSEI VANISH!"))
        assert run(agent, "code?").text == "Try CS 108."


# ---- grounding: no course names that didn't come from a tool -----------------
class RealishTools(FakeTools):
    """Returns course JSON like the real server: CS 108 and CS 300 only."""

    async def __call__(self, name, args):
        self.calls.append((name, args))
        return json.dumps({"results": [
            {"course": "CS 108", "title": "Introduction to Computing",
             "sections": [{"section": "CS 108-A"}, {"section": "CS 108-B"}],
             "description": "Intro to programming."},
            {"course": "CS 300", "title": "Special Topics: Human-Centered AI",
             "sections": [{"section": "CS 300-A"}], "description": "AI and people."}]})


def make_real(mcp_tools, *replies, audit=None):
    llm, tools = FakeLLM(*replies), RealishTools()
    return SenseiAgent(llm, mcp_tools, tools, audit=audit), llm, tools


class TestGrounding:
    def test_course_code_extraction(self):
        text = "Try CS 108-A, BIOL 141L, or CS108. Meets MWF 11:00 AM, Fall 2025."
        assert course_codes(text) == {"CS 108", "BIOL 141L"}

    def test_grounded_reply_passes(self, mcp_tools):
        agent, llm, _ = make_real(mcp_tools, use(call("find_courses", query="ai")),
                                  say("Take CS 300-A: Human-Centered AI."))
        r = run(agent, "AI and people?")
        assert r.text == "Take CS 300-A: Human-Centered AI." and len(llm.requests) == 2

    def test_the_soc_202_bug(self, mcp_tools, tmp_path):
        """Real failure from 2026-12-08: model skipped the tool and invented SOC 202 / CS 305."""
        audit = AuditLog(session_id="soc", path=tmp_path / "a.jsonl")
        agent, llm, tools = make_real(
            mcp_tools,
            say("Take SOC 202: AI and Society. Avoid CS 305 (full)."),  # invented, no tool call
            use(call("find_courses", query="artificial intelligence society")),
            say("CS 300: Special Topics: Human-Centered AI fits you."),
            audit=audit)
        r = run(agent, "AI and its impact on communities?")
        assert "SOC 202" not in r.text and "CS 305" not in r.text
        assert r.text.startswith("CS 300")
        assert tools.calls == [("find_courses", {"query": "artificial intelligence society"})]
        correction = llm.requests[1]["messages"][-1]
        assert correction["role"] == "system" and "CS 305, SOC 202" in correction["content"]
        assert llm.requests[1]["tools"]                     # retry may search
        events = [json.loads(l) for l in (tmp_path / "a.jsonl").read_text().splitlines()]
        g = [e for e in events if e["event"] == "grounding"]
        assert g[0]["ungrounded"] == ["CS 305", "SOC 202"] and g[1]["passed"]

    def test_stubborn_model_gets_forced_search(self, mcp_tools, tmp_path):
        """Model invents twice and never searches: the agent searches for it."""
        audit = AuditLog(session_id="force", path=tmp_path / "a.jsonl")
        agent, llm, tools = make_real(
            mcp_tools, say("Take SOC 202."), say("Really, SOC 202."),
            say("CS 300: Special Topics: Human-Centered AI is your path."), audit=audit)
        r = run(agent, "I want to study artificial intelligence and its impact on society")
        assert tools.calls == [("find_courses",
                                {"query": "study artificial intelligence impact society"})]
        assert r.text.startswith("CS 300")
        assert llm.requests[-1]["tools"] is None            # must answer, no more tools
        events = [json.loads(l) for l in (tmp_path / "a.jsonl").read_text().splitlines()]
        assert any(e["event"] == "guardrail" and e["rule"] == "forced_search" for e in events)

    def test_hallucination_after_forced_search_gets_fallback(self, mcp_tools):
        agent, _, _ = make_real(mcp_tools, say("Take SOC 202."), say("SOC 202!"),
                                say("Still SOC 202."))
        r = run(agent, "AI?")
        assert "SOC 202" not in r.text and "could not confirm" in r.text

    def test_courses_from_earlier_turns_stay_grounded(self, mcp_tools):
        agent, llm, _ = make_real(mcp_tools, use(call("find_courses", query="code")),
                                  say("CS 108 is the start."),
                                  say("Yes, CS 108-B is in the afternoon."))
        run(agent, "coding?")
        r = run(agent, "is there an afternoon one?")
        assert r.text.startswith("Yes, CS 108-B") and len(llm.requests) == 3

    def test_courses_in_descriptions_count(self, mcp_tools):
        """'A continuation of CS 108, CS 106, or CS 104' makes CS 104 a real, citable course."""
        agent, _, _ = make(mcp_tools, use(call("find_courses", query="data structures")),
                           say("CS 108-A comes first."))
        r = run(agent, "data structures?")   # FakeTools result text contains "CS 108-A"
        assert r.text == "CS 108-A comes first."

    def test_reply_without_courses_needs_no_tool(self, mcp_tools):
        agent, llm, _ = make(mcp_tools, say("What subject calls to you?"))
        assert run(agent, "hi").text == "What subject calls to you?"
        assert len(llm.requests) == 1


# ---- unsearched "nothing found" claims (the copycat collapse) ---------------
class EmptySearchTools(FakeTools):
    """First search finds nothing (like 'beginner coding' did); later ones find CS 300."""

    async def __call__(self, name, args):
        self.calls.append((name, args))
        if len(self.calls) == 1:
            return json.dumps({"query": args.get("query"), "total_courses": 0, "results": []})
        return json.dumps({"total_courses": 1, "results": [
            {"course": "CS 300", "title": "Special Topics: Human-Centered AI",
             "sections": [{"section": "CS 300-A"}], "description": "AI."}]})


class TestUnsearchedClaims:
    def test_claim_after_real_empty_search_is_allowed(self, mcp_tools):
        agent = SenseiAgent(FakeLLM(use(call("find_courses", query="robotics")),
                                    say("No courses on robotics this fall, young grasshopper.")),
                            mcp_tools, EmptySearchTools())
        assert run(agent, "robotics?").text.startswith("No courses on robotics")

    def test_claim_without_searching_is_blocked(self, mcp_tools, tmp_path):
        audit = AuditLog(session_id="lie", path=tmp_path / "a.jsonl")
        tools = EmptySearchTools()
        tools.calls.append(("warmup", {}))   # skip the empty first result
        llm = FakeLLM(say("I couldn't find any courses on artificial intelligence."),
                      use(call("find_courses", query="artificial intelligence")),
                      say("CS 300: Special Topics: Human-Centered AI is your path."))
        agent = SenseiAgent(llm, mcp_tools, tools, audit=audit)
        r = run(agent, "artificial intelligence classes")
        assert r.text.startswith("CS 300")
        assert "did not search" in llm.requests[1]["messages"][-1]["content"]
        events = [json.loads(l) for l in (tmp_path / "a.jsonl").read_text().splitlines()]
        assert any(e["event"] == "guardrail" and e["rule"] == "unsearched_claim" for e in events)

    def test_stubborn_unsearched_claim_gets_forced_search(self, mcp_tools):
        tools = EmptySearchTools()
        tools.calls.append(("warmup", {}))
        llm = FakeLLM(say("I couldn't find any courses on machine learning."),
                      say("Still nothing on machine learning, sorry."),
                      say("CS 300: Special Topics: Human-Centered AI touches on this."))
        agent = SenseiAgent(llm, mcp_tools, tools)
        r = run(agent, "machine learning")
        assert tools.calls[1:] == [("find_courses", {"query": "machine"})]  # forced search
        assert r.text.startswith("CS 300")

    @pytest.mark.parametrize("text", [
        "I couldn't find any courses on AI.", "There are no classes on robotics.",
        "Still nothing on machine learning, sorry.", "Calvin doesn't offer any AI courses.",
        "That isn't available this fall.", "Try searching for 'data science'.",
        "No matching courses, young grasshopper.", "We don't have any robotics classes."])
    def test_claim_phrasings_detected(self, text):
        assert agent_mod.NO_RESULTS_CLAIM.search(text)

    @pytest.mark.parametrize("text", [
        "CS 108 has no prerequisites listed.", "What subject calls to you?",
        "CS 300 is a great fit; seats are open."])
    def test_normal_replies_not_flagged(self, text):
        assert not agent_mod.NO_RESULTS_CLAIM.search(text)

    def test_never_tells_student_to_search_without_searching(self, mcp_tools):
        llm = FakeLLM(say("Try searching for keywords like 'intelligent systems'."),
                      use(call("find_courses", query="intelligent systems")),
                      say("CS 300: Special Topics: Human-Centered AI fits."))
        tools = EmptySearchTools()
        tools.calls.append(("warmup", {}))
        r = run(SenseiAgent(llm, mcp_tools, tools), "intelligent systems")
        assert r.text.startswith("CS 300")

    def test_the_six_turn_collapse(self, mcp_tools):
        """Real session 2026-12-08 14:26: after one empty search, the model answered every
        later question with 'I couldn't find...' without searching. Each such reply must
        now be blocked and turned into a real search."""
        tools = EmptySearchTools()
        llm = FakeLLM(
            # turn 1: real search, empty -> honest "couldn't find" is allowed
            use(call("find_courses", query="beginner coding")),
            say("I couldn't find any courses on beginner coding."),
            # turn 2: lazy copycat reply -> blocked -> model searches -> real answer
            say("I couldn't find any courses on artificial intelligence."),
            use(call("find_courses", query="artificial intelligence")),
            say("CS 300: Special Topics: Human-Centered AI is your path."))
        agent = SenseiAgent(llm, mcp_tools, tools)
        run(agent, "I'm interested in learning how to code. What classes can I take?")
        r = run(agent, "artificial intelligence classes")
        assert r.text.startswith("CS 300")
        assert [c[1]["query"] for c in tools.calls] == ["beginner coding",
                                                        "artificial intelligence"]
        # turn 1's search is still visible to the model in turn 2
        sent = llm.requests[2]["messages"]
        assert any(m["role"] == "tool" and "beginner coding" not in m.get("content", "")
                   and "[earlier]" in m.get("content", "") for m in sent)


# ---- compact memory from real tool output -------------------------------------
class TestRemember:
    def test_real_find_courses_output(self):
        from sensei.mcp_service import find_courses
        msgs = remember("find_courses", {"query": "computer science for beginners"},
                        find_courses("computer science for beginners"))
        assert msgs[0]["tool_calls"][0]["function"]["name"] == "find_courses"
        assert "CS 108 Introduction to Computing (sections A, B)" in msgs[1]["content"]
        assert len(msgs[1]["content"]) <= 920

    def test_real_section_details_output(self):
        from sensei.mcp_service import get_section_details
        msgs = remember("get_section_details", {"section_name": "CS 108-A"},
                        get_section_details("CS 108-A"))
        assert "CS 108-A: Introduction to Computing" in msgs[1]["content"]

    def test_weird_output_never_crashes(self):
        assert remember("find_courses", {}, '{"results": ["x", 3]}')[1]["role"] == "tool"
        assert remember("find_courses", {}, "not json")[1]["content"] == "[earlier] not json"


# ---- tool calls written as text ---------------------------------------------
SCHEMAS = {"find_courses": SCHEMA,
           "get_section_details": {"type": "object", "required": ["section_name"],
                                   "properties": {"section_name": {"type": "string"}}}}


class TestTextToolCalls:
    @pytest.mark.parametrize("text, expected", [
        ('find_courses("programming introduction")', {"query": "programming introduction"}),
        ("find_courses(query='art')", {"query": "art"}),
        ('`find_courses("art")`', {"query": "art"}),
        ('<tool_call>{"name": "find_courses", "arguments": {"query": "art"}}</tool_call>',
         {"query": "art"}),
        ('{"name": "find_courses", "arguments": {"query": "art"}}', {"query": "art"}),
        ('find_courses "artificial intelligence society"',      # real 2026-12-08 reply
         {"query": "artificial intelligence society"}),
        ("find_courses: art history", {"query": "art history"}),
    ])
    def test_formats_recognized(self, text, expected):
        calls = parse_text_tool_calls(text, SCHEMAS)
        assert calls == [{"function": {"name": "find_courses", "arguments": expected}}]

    @pytest.mark.parametrize("text", [
        "Young grasshopper, try CS 108.",
        "I used find_courses to look this up for you.",   # prose, not a call
        'delete_everything("now")',                       # not an offered tool
        'find_courses(__import__("os").system("rm -rf /"))',  # non-literal: refused
    ])
    def test_normal_or_unsafe_text_ignored(self, text):
        assert parse_text_tool_calls(text, SCHEMAS) == []

    def test_the_instruct_model_bug(self, mcp_tools, tmp_path):
        """Real failure from 2026-12-08: qwen3 instruct replied with the call as text."""
        audit = AuditLog(session_id="txt", path=tmp_path / "a.jsonl")
        agent, llm, tools = make_real(mcp_tools, say('find_courses("programming introduction")'),
                                      say("CS 108: Introduction to Computing is your start."),
                                      audit=audit)
        r = run(agent, "How do I learn to code?")
        assert tools.calls == [("find_courses", {"query": "programming introduction"})]
        assert r.text.startswith("CS 108") and "find_courses" not in r.text
        events = [json.loads(l) for l in (tmp_path / "a.jsonl").read_text().splitlines()]
        assert any(e["event"] == "guardrail" and e["rule"] == "text_tool_call" for e in events)

    def test_the_no_parens_bug(self, mcp_tools):
        """Real failure: retry reply 'find_courses "..."' (no parentheses) reached the student."""
        agent, _, tools = make_real(mcp_tools, say("CS 380: AI and Society is great."),
                                    say('find_courses "artificial intelligence society"'),
                                    say("CS 300: Special Topics: Human-Centered AI fits."))
        r = run(agent, "AI and society?")
        assert tools.calls == [("find_courses", {"query": "artificial intelligence society"})]
        assert r.text.startswith("CS 300") and "find_courses" not in r.text

    def test_any_tool_name_in_reply_is_blocked(self, mcp_tools):
        agent, _, _ = make(mcp_tools, say("I will now use find_courses for you, grasshopper."),
                           say("What subject calls to you?"))
        assert run(agent, "hi").text == "What subject calls to you?"

    def test_retry_message_does_not_invite_text_calls(self, mcp_tools):
        agent, llm, _ = make_real(mcp_tools, say("Take SOC 202."), say("ok"))
        run(agent, "AI?")
        correction = llm.requests[1]["messages"][-1]["content"]
        assert "tool-calling interface" in correction and "Call find_courses" not in correction

    def test_tool_syntax_never_shown_to_student(self, mcp_tools):
        agent, _, _ = make(mcp_tools, say('Let me check: find_courses("art") ok?'),
                           say("What kind of art calls to you?"))
        r = run(agent, "art")
        assert r.text == "What kind of art calls to you?"


# ---- thinking leaks ----------------------------------------------------------
# The real qwen3:4b reply from the first live test: reasoning, then </think>, then the answer
LEAKED = """Okay, let's see. The user wants to learn how to code as a beginner.
I called the find_courses function...
Yes, this should work.
</think>

Young grasshopper, here are two beginner-friendly coding courses."""


class TestThinkingLeaks:
    def test_qwen3_missing_open_tag(self):
        visible, thinking = split_thinking(LEAKED)
        assert visible == "Young grasshopper, here are two beginner-friendly coding courses."
        assert thinking.startswith("Okay, let's see")

    def test_full_think_block(self):
        assert split_thinking("<think>hmm</think>Answer.") == ("Answer.", "hmm")

    def test_unclosed_think(self):
        assert split_thinking("Answer.<think>still going") == ("Answer.", "still going")

    def test_clean_reply_untouched(self):
        assert split_thinking("Just an answer.") == ("Just an answer.", None)

    def test_agent_hides_leak_but_audits_it(self, mcp_tools, tmp_path):
        audit = AuditLog(session_id="leak", path=tmp_path / "a.jsonl")
        agent, _, _ = make(mcp_tools, use(call("find_courses", query="intro programming")),
                           say(LEAKED), audit=audit)
        r = run(agent, "how do I learn to code?")
        assert "</think>" not in r.text and "Okay, let's see" not in r.text
        events = [json.loads(l) for l in (tmp_path / "a.jsonl").read_text().splitlines()]
        assert any(e["event"] == "guardrail" and e["rule"] == "thinking_leak" for e in events)
        assert any(e["event"] == "model_reply" and (e["thinking"] or "").startswith("Okay")
                   for e in events)


# ---- audit log ---------------------------------------------------------------
class TestAuditLog:
    def test_full_turn_is_audited(self, mcp_tools, tmp_path):
        audit = AuditLog(session_id="t1", path=tmp_path / "audit.jsonl")
        agent, _, _ = make(mcp_tools, use(call("find_courses", query="art"), call("nope")),
                           say("Art courses."), audit=audit)
        run(agent, "art please")
        events = [json.loads(l) for l in (tmp_path / "audit.jsonl").read_text().splitlines()]
        kinds = [e["event"] for e in events]
        assert kinds == ["user_message", "model_reply", "tool_call", "tool_call",
                         "model_reply", "grounding", "assistant_message"]
        assert all(e["session_id"] == "t1" and e["turn"] == 1 for e in events)
        ok, blocked = events[2], events[3]
        assert ok["tool"] == "find_courses" and ok["args"] == {"query": "art"}
        assert ok["status"] == "ok" and "CS 108-A" in ok["result"]
        assert blocked["status"] == "blocked"
        assert events[-1]["content"] == "Art courses."

    def test_turns_increment(self, mcp_tools, tmp_path):
        audit = AuditLog(session_id="t2", path=tmp_path / "a.jsonl")
        agent, _, _ = make(mcp_tools, say("one"), say("two"), audit=audit)
        run(agent, "a")
        run(agent, "b")
        turns = {json.loads(l)["turn"] for l in (tmp_path / "a.jsonl").read_text().splitlines()}
        assert turns == {1, 2}

    def test_guardrail_events_logged(self, mcp_tools, tmp_path):
        audit = AuditLog(session_id="t3", path=tmp_path / "a.jsonl")
        agent, _, _ = make(mcp_tools, audit=audit)
        run(agent, "a" * 5000)
        events = [json.loads(l) for l in (tmp_path / "a.jsonl").read_text().splitlines()]
        assert any(e["event"] == "guardrail" and e["rule"] == "max_user_message_chars"
                   for e in events)
