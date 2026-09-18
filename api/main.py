from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

load_dotenv()

from api.audit_log import AuditEntry, record as record_audit_entry
from providers import ALL_PROVIDERS
from rag.citations import extract_cited_articles
from rag.pipeline import answer_question

app = FastAPI(title="Converse Bank RAG Assessment")


class AskRequest(BaseModel):
    question: str
    provider: str = "gemini"
    top_k: int = 5


class AskResponse(BaseModel):
    question: str
    provider: str
    model: str
    answer: str | None
    cited_articles: list[int]
    retrieved_articles: list[int]
    prompt_tokens: int
    completion_tokens: int
    ttft_seconds: float | None
    total_seconds: float
    cost_usd: float
    error_type: str | None


@app.get("/health")
def health():
    return {"status": "ok", "providers": ALL_PROVIDERS}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    result = answer_question(req.question, req.provider, top_k=req.top_k)
    response = result.response
    cited = sorted(extract_cited_articles(response.text))
    retrieved = sorted({c["article_num"] for c in result.retrieved_chunks})

    record_audit_entry(AuditEntry(
        question=req.question,
        provider=req.provider,
        model=response.model,
        retrieved_articles=retrieved,
        cited_articles=cited,
        answer=response.text,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        ttft_seconds=response.ttft_seconds,
        total_seconds=response.total_seconds,
        cost_usd=response.cost_usd,
        error_type=response.error_type,
    ))

    return AskResponse(
        question=req.question,
        provider=req.provider,
        model=response.model,
        answer=response.text,
        cited_articles=cited,
        retrieved_articles=retrieved,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        ttft_seconds=response.ttft_seconds,
        total_seconds=response.total_seconds,
        cost_usd=response.cost_usd,
        error_type=response.error_type,
    )
