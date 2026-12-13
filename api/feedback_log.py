"""Append-only log of real human feedback on answers, from the Ask tab's
thumbs up / thumbs down buttons.

This is the actual human-in-the-loop signal for the system: a person
looks at a specific answer and says whether it was good or bad. It's
kept separate from `audit_log.py`'s automated grounding check, which
runs on every call whether a human ever looks at it or not, so the two
are never conflated. `request_id` ties a row here back to the matching
row in `logs/audit_log.jsonl`.
"""
import dataclasses
import json
import pathlib
from datetime import datetime, timezone
from typing import Literal

LOG_PATH = pathlib.Path(__file__).resolve().parent.parent / "logs" / "feedback.jsonl"


@dataclasses.dataclass
class FeedbackEntry:
    request_id: str
    question: str
    provider: str
    model: str
    answer: str | None
    vote: Literal["up", "down"]


def record(entry: FeedbackEntry) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.now(timezone.utc).isoformat(), **dataclasses.asdict(entry)}
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
