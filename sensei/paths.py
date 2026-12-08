"""Central file paths so scripts work no matter which folder you run them from."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "AY25FA25_Sections.json"
LOG_FILE = ROOT / "logs" / "conversations.jsonl"
AUDIT_FILE = ROOT / "logs" / "audit.jsonl"
EVAL_DIR = ROOT / "eval"
