import uuid
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

load_dotenv()

from api.audit_log import AuditEntry, record as record_audit_entry
from api.feedback_log import FeedbackEntry, record as record_feedback_entry
from providers import ALL_PROVIDERS
from rag.citations import extract_cited_articles
from rag.pipeline import answer_question

app = FastAPI(title="Converse Bank RAG Assessment")


class AskRequest(BaseModel):
    question: str
    provider: str = "gemini"
    top_k: int = Field(5, ge=1, le=20)


class AskResponse(BaseModel):
    request_id: str
    question: str
    provider: str
    model: str
    answer: str | None
    cited_articles: list[int]
    retrieved_articles: list[int]
    retrieved_context: str
    ungrounded_citations: list[int]
    prompt_tokens: int
    completion_tokens: int
    ttft_seconds: float | None
    total_seconds: float
    cost_usd: float
    error_type: str | None


class FeedbackRequest(BaseModel):
    request_id: str
    question: str
    provider: str
    model: str
    answer: str | None
    vote: Literal["up", "down"]


@app.get("/health")
def health():
    return {"status": "ok", "providers": ALL_PROVIDERS}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    result = answer_question(req.question, req.provider, top_k=req.top_k)
    response = result.response

    fields = dict(
        request_id=uuid.uuid4().hex,
        question=req.question,
        provider=req.provider,
        model=response.model,
        answer=response.text,
        cited_articles=sorted(extract_cited_articles(response.text)),
        retrieved_articles=sorted({c["article_num"] for c in result.retrieved_chunks}),
        ungrounded_citations=result.ungrounded_citations,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        ttft_seconds=response.ttft_seconds,
        total_seconds=response.total_seconds,
        cost_usd=response.cost_usd,
        error_type=response.error_type,
    )

    record_audit_entry(AuditEntry(**fields))
    return AskResponse(**fields, retrieved_context=result.context)


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    record_feedback_entry(FeedbackEntry(**req.model_dump()))
    return {"status": "ok"}
