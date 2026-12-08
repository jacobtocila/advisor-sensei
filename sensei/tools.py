"""Bridge between MCP tool definitions and Ollama's tool-calling format.

The MCP server describes each tool with a JSON Schema (generated from the Python
type hints and docstring). Ollama wants the same information in a slightly
different wrapper. This module does that conversion, and validates the arguments
a model sends back before anything is executed.
"""
from __future__ import annotations

import json
from typing import Any

# Map JSON Schema type names to the Python types we accept for them.
_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}

MAX_STRING_ARG_CHARS = 200  # no legitimate course query needs more than this


class ToolValidationError(ValueError):
    """Raised when a model asks for a tool call we refuse to run."""


def mcp_tool_to_ollama(tool: Any) -> dict:
    """Convert an MCP Tool (from session.list_tools()) to Ollama's tool format.

    MCP:    {"name": ..., "description": ..., "inputSchema": {...}}
    Ollama: {"type": "function", "function": {"name": ..., "description": ..., "parameters": {...}}}
    """
    schema = dict(tool.inputSchema or {"type": "object", "properties": {}})
    schema.pop("title", None)  # noise for the model
    props = {}
    for name, spec in schema.get("properties", {}).items():
        spec = {k: v for k, v in spec.items() if k != "title"}
        props[name] = spec
    schema["properties"] = props
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": " ".join((tool.description or "").split()),
            "parameters": schema,
        },
    }


def parse_arguments(raw: Any) -> dict:
    """Models return arguments as a dict or, sometimes, as a JSON string."""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as e:
            raise ToolValidationError(f"arguments are not valid JSON: {e.msg}") from None
        if isinstance(parsed, dict):
            return parsed
    raise ToolValidationError("arguments must be a JSON object")


def validate_arguments(schema: dict, args: dict) -> dict:
    """Check args against a tool's JSON Schema. Returns cleaned args or raises.

    Covers what matters for our tools: required keys present, no unknown keys,
    correct types, and no absurdly long strings.
    """
    props: dict = schema.get("properties", {})
    required: list = schema.get("required", [])

    missing = [k for k in required if k not in args]
    if missing:
        raise ToolValidationError(f"missing required argument(s): {', '.join(missing)}")

    unknown = [k for k in args if k not in props]
    if unknown:
        raise ToolValidationError(f"unknown argument(s): {', '.join(unknown)}")

    cleaned = {}
    for key, value in args.items():
        expected = props[key].get("type")
        allowed = _JSON_TYPES.get(expected)
        # bool is a subclass of int in Python; don't let True pass as an integer
        if allowed and (not isinstance(value, allowed) or
                        (expected in ("integer", "number") and isinstance(value, bool))):
            raise ToolValidationError(
                f"argument '{key}' must be {expected}, got {type(value).__name__}")
        if isinstance(value, str):
            value = value.strip()
            if not value and key in required:
                raise ToolValidationError(f"argument '{key}' cannot be empty")
            if len(value) > MAX_STRING_ARG_CHARS:
                raise ToolValidationError(
                    f"argument '{key}' is too long ({len(value)} > {MAX_STRING_ARG_CHARS} chars)")
        cleaned[key] = value
    return cleaned


# ---- Fallback: tool calls the model wrote as plain text ----------------------
# Small models sometimes print a call instead of using the tools API, e.g.
#   find_courses("programming introduction")
#   <tool_call>{"name": "find_courses", "arguments": {"query": "art"}}</tool_call>
#   {"name": "find_courses", "arguments": {"query": "art"}}
# We recognize those (only for tools we offered) and run them for real.

import ast  # noqa: E402
import re  # noqa: E402

_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def _call(name: str, args: dict) -> dict:
    return {"function": {"name": name, "arguments": args}}


def _from_json(blob: str, schemas: dict) -> dict | None:
    try:
        obj = json.loads(blob)
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and obj.get("name") in schemas:
        args = obj.get("arguments", obj.get("parameters", {}))
        return _call(obj["name"], args if isinstance(args, dict) else {})
    return None


def _from_python_call(line: str, schemas: dict) -> dict | None:
    """Parse `tool("x")` or `tool(query="x")` safely: only literal arguments allowed."""
    try:
        node = ast.parse(line.strip().rstrip(";"), mode="eval").body
    except SyntaxError:
        return None
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in schemas):
        return None
    name = node.func.id
    params = list(schemas[name].get("properties", {}))
    args = {}
    try:
        for i, a in enumerate(node.args):
            if i >= len(params):
                return None
            args[params[i]] = ast.literal_eval(a)
        for kw in node.keywords:
            if kw.arg is None:
                return None
            args[kw.arg] = ast.literal_eval(kw.value)
    except ValueError:  # not a literal: refuse rather than evaluate anything
        return None
    return _call(name, args)


def _from_bare(line: str, schemas: dict) -> dict | None:
    """Parse `tool "x"`, `tool: x`, `tool x` for single-parameter tools."""
    m = re.match(r"^\s*([a-z_]+)\b\s*[:(]?\s*(.*?)\s*\)?\s*$", line, re.S)
    if not m or m.group(1) not in schemas:
        return None
    params = list(schemas[m.group(1)].get("properties", {}))
    value = m.group(2).strip().strip("\"'`").strip()
    # anything code-like (calls, assignments) is refused; only plain words pass
    if len(params) != 1 or not value or any(ch in value for ch in "=()[]{};"):
        return None
    return _call(m.group(1), {params[0]: value})


def parse_text_tool_calls(text: str, schemas: dict) -> list[dict]:
    """Return tool calls written as text, or [] if the text is a normal reply.

    Only fires when the reply is essentially *just* calls, so a sentence that
    happens to mention a tool name is left alone.
    """
    text = (text or "").strip().strip("`").strip()
    if not text:
        return []
    tagged = _TOOL_CALL_TAG.findall(text)
    if tagged:
        calls = [c for c in (_from_json(b, schemas) for b in tagged) if c]
        return calls
    if text.startswith("{"):
        c = _from_json(text, schemas)
        return [c] if c else []
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if lines and lines[0].strip().lower() in {"python", "json", "tool_code"}:
        lines = lines[1:]   # leftover code-fence language tag
    calls = [_from_python_call(ln, schemas) or _from_bare(ln, schemas) for ln in lines]
    return calls if calls and all(calls) else []


def mentions_tool_syntax(text: str, schemas: dict) -> bool:
    """True if a reply mentions a tool by name or contains tool markup.

    Tool names like find_courses never appear in normal speech, so any mention
    means the model is leaking its plumbing to the student.
    """
    text = text or ""
    return any(re.search(rf"\b{re.escape(n)}\b", text) for n in schemas) or "<tool_call>" in text


_STOPWORDS = set("""a an and are as at be but by can class classes course courses do does for from
have how i i'm if in into is it its me more my of on or should so some take than that the their
them then there these they this to too use using want was what when where which who why will with
would you your about also any just like learn learning get know need take want write experienced
interested really much many help find show tell""".split())


# Tiny synonym map for the exact-word catalog search. A stopgap until hybrid
# (embedding) search lands; the eval set will show what it's missing.
_SYNONYMS = {
    "code": ["programming", "computing"], "coding": ["programming", "computing"],
    "coder": ["programming"], "programmer": ["programming"],
    "ai": ["artificial", "intelligence"], "artificial": ["ai"],
    "beginner": ["introduction"], "beginners": ["introduction"], "intro": ["introduction"],
}


def keyword_query(message: str, limit: int = 12) -> str:
    """Content words from a student's message, for the forced-search fallback.

    Keeps all of them (up to a limit): the catalog search ranks by how many
    words match, so more real terms beat a too-short query.
    """
    words = re.findall(r"[a-z][a-z'-]*", (message or "").lower())
    seen, out = set(), []
    for w in words:
        if w in _STOPWORDS or (len(w) <= 2 and w != "ai"):
            continue
        for term in [w, *_SYNONYMS.get(w, [])]:
            if term not in seen:
                seen.add(term)
                out.append(term)
    return " ".join(out[:limit])
