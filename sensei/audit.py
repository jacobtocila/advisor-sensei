"""Append-only audit log: every message in and out, and every tool call, per turn.

One JSON object per line in logs/audit.jsonl. Each line has:
  ts, session_id, turn, event, ...event-specific fields

Events:
  session_start   model, think, tools offered
  user_message    content
  model_reply     step, content, thinking, tool_calls requested, latency_ms
  tool_call       step, tool, args, status (ok|error|blocked|duplicate), result, latency_ms
  guardrail       rule that fired and what it did
  assistant_message  final text shown to the student
  session_end     rating, notes

Read it back with:  python -m scripts.show_audit
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from sensei.paths import AUDIT_FILE


class AuditLog:
    def __init__(self, session_id: str | None = None, path: Path | str = AUDIT_FILE):
        self.path = Path(path)
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.turn = 0

    def next_turn(self) -> int:
        self.turn += 1
        return self.turn

    def event(self, event: str, **fields) -> dict:
        record = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "session_id": self.session_id,
            "turn": self.turn,
            "event": event,
            **fields,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        return record


class NullAudit(AuditLog):
    """Drop-in that records nothing (for tests or when auditing is off)."""

    def __init__(self):
        super().__init__(session_id="null", path="/dev/null")

    def event(self, event: str, **fields) -> dict:
        return {"event": event, **fields}
