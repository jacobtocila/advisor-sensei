#!/usr/bin/env python3
"""Pretty-print the audit log, grouped by turn.

Usage:
  python -m scripts.show_audit                 # latest session
  python -m scripts.show_audit --session ID    # a specific session
  python -m scripts.show_audit --list          # list sessions
  python -m scripts.show_audit --full          # don't truncate tool results
"""
import argparse
import json
from collections import OrderedDict

from sensei.paths import AUDIT_FILE

ICON = {"ok": "🔧", "duplicate": "♻️", "blocked": "🛑", "error": "⚠️"}


def load(path=AUDIT_FILE):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clip(text, n):
    text = str(text or "").replace("\n", " ")
    return text if n is None or len(text) <= n else text[:n] + "…"


def show(events, full=False):
    width = None if full else 160
    turns = OrderedDict()
    for e in events:
        turns.setdefault(e["turn"], []).append(e)
    for turn, evs in turns.items():
        print(f"\n━━━ turn {turn} " + "━" * 60 if turn else "\n━━━ session " + "━" * 57)
        for e in evs:
            kind = e["event"]
            if kind == "session_start":
                print(f"  model={e['model']} think={e['think']} tools={', '.join(e['tools'])}")
            elif kind == "user_message":
                print(f"  🎓 USER      {clip(e['content'], width)}")
            elif kind == "model_reply":
                asked = ", ".join(f"{c['tool']}({json.dumps(c['args'])})" for c in e["tool_calls"])
                what = f"→ calls {asked}" if asked else f"→ {clip(e['content'], width)}"
                print(f"  🤖 MODEL #{e['step']}  {e['latency_ms']:.0f}ms {what}")
                if e.get("thinking"):
                    print(f"     💭 {clip(e['thinking'], width)}")
            elif kind == "tool_call":
                err = f"  ({e['error']})" if e.get("error") else ""
                print(f"  {ICON.get(e['status'], '?')} TOOL      {e['tool']}({json.dumps(e['args'])}) "
                      f"[{e['status']}, {e.get('latency_ms', 0):.0f}ms]{err}")
                print(f"     ↳ {clip(e['result'], width)}")
            elif kind == "guardrail":
                print(f"  🛡️  GUARD     {e['rule']}: {e.get('action')} {e.get('detail', '')}")
            elif kind == "assistant_message":
                print(f"  🧘 SENSEI    {clip(e['content'], None if full else 400)}")
            elif kind == "session_end":
                print(f"  ⭐ rating={e.get('rating')} notes={e.get('notes')}")
            elif kind == "error":
                print(f"  ⚠️  ERROR     {e.get('detail')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session")
    p.add_argument("--list", action="store_true")
    p.add_argument("--full", action="store_true")
    a = p.parse_args()

    events = load()
    if not events:
        print(f"No audit log yet at {AUDIT_FILE}. Chat with the sensei first.")
        return
    sessions = list(OrderedDict.fromkeys(e["session_id"] for e in events))
    if a.list:
        for s in sessions:
            n = sum(1 for e in events if e["session_id"] == s and e["event"] == "user_message")
            print(f"{s}  ({n} messages)")
        return
    sid = a.session or sessions[-1]
    print(f"Session {sid}")
    show([e for e in events if e["session_id"] == sid], full=a.full)


if __name__ == "__main__":
    main()
