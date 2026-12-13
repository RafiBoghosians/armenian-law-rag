"""Orchestrates retrieve -> assemble context -> generate.

This is the single pipeline the live API, the Streamlit app, and the
benchmark harness all call -- the benchmark's whole point is comparing
providers on an *identical* pipeline, so there must be exactly one
code path for it, not one per caller.
"""
import dataclasses

from providers import safe_generate
from providers.base import ProviderResponse
from rag.citations import ungrounded_citations as find_ungrounded_citations
from rag.prompt_templates import SYSTEM_PROMPT, assemble_context, build_user_prompt, select_chunks
from retrieval.hybrid_retriever import HybridRetriever

_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


@dataclasses.dataclass
class AnswerResult:
    question: str
    provider: str
    retrieved_chunks: list[dict]
    context: str
    response: ProviderResponse
    ungrounded_citations: list[int]

    @property
    def retrieved_articles(self) -> set[int]:
        return {c["article_num"] for c in self.retrieved_chunks}


def answer_question(question: str, provider_name: str, top_k: int = 5) -> AnswerResult:
    chunks = get_retriever().retrieve(question, top_k=top_k)
    # anything over the budget never reaches the model, so it must not count as retrieved
    chunks = select_chunks(chunks)
    context = assemble_context(chunks)
    user_prompt = build_user_prompt(question, context)

    response = safe_generate(provider_name, SYSTEM_PROMPT, user_prompt)

    retrieved_articles = {c["article_num"] for c in chunks}
    flagged = find_ungrounded_citations(response.text, retrieved_articles) if response.ok else []

    return AnswerResult(
        question=question,
        provider=provider_name,
        retrieved_chunks=chunks,
        context=context,
        response=response,
        ungrounded_citations=flagged,
    )
