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
