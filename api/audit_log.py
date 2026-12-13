"""Append-only audit trail for every /ask call.

For a regulatory/legal internal tool, "who asked what, what law text was
the answer grounded in, and what did the system actually say" is the
first thing a compliance review or a dispute would ask for -- this isn't
a debugging log, it's the audit record. Kept as a simple append-only
JSONL file rather than a database: durable, human-greppable, trivial to
ship to a real log pipeline (SIEM, object storage, etc.) later without
changing the write path.

`ungrounded_citations` is the pipeline's basic feedback-loop mechanism:
rag.pipeline.answer_question checks, on every live call, whether the
model cited an article that wasn't actually in its retrieved context,
and that result lands here. It doesn't change that answer after the
fact, but it means every ungrounded citation the system has ever
produced is queryable in one place -- `grep '"ungrounded_citations": \\[[^]]'
logs/audit_log.jsonl` finds every occurrence -- instead of only being
noticed if someone happens to run a benchmark and read that one row.

`request_id` links a row here to a row in `logs/feedback.jsonl` (see
`api/feedback_log.py`), if a person using the Ask tab actually voted on
that answer. That vote is the real human-in-the-loop signal; this file
on its own is only an automated check, not a human judgment.
"""
import dataclasses
import json
import pathlib
from datetime import datetime, timezone

LOG_PATH = pathlib.Path(__file__).resolve().parent.parent / "logs" / "audit_log.jsonl"


@dataclasses.dataclass
class AuditEntry:
    request_id: str
    question: str
    provider: str
    model: str
    retrieved_articles: list[int]
    cited_articles: list[int]
    ungrounded_citations: list[int]
    answer: str | None
    prompt_tokens: int
    completion_tokens: int
    ttft_seconds: float | None
    total_seconds: float
    cost_usd: float
    error_type: str | None


def record(entry: AuditEntry) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.now(timezone.utc).isoformat(), **dataclasses.asdict(entry)}
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
