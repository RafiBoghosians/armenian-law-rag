"""Local multilingual embedding model, shared across ingestion and query time.

Kept independent of all three benchmarked LLM providers on purpose: if
retrieval used e.g. Gemini's embedding API, a Gemini-specific embedding
bias would leak into "which LLM answers best", contaminating the
benchmark. A fixed local embedder keeps retrieval identical across all
three provider runs so the benchmark only measures generation quality.
It also means embedding 67 articles doesn't burn any provider's free-tier
rate limit.

E5 models are trained with an instruction prefix baked into the training
data ("query: " / "passage: ") -- omitting it measurably hurts retrieval
quality, so embed_query and embed_documents are kept as separate methods
rather than one generic embed().
"""
import functools

from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-base"


@functools.lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def embed_documents(texts: list[str]) -> list[list[float]]:
    prefixed = [f"passage: {t}" for t in texts]
    return _model().encode(prefixed, normalize_embeddings=True, show_progress_bar=False).tolist()


def embed_query(text: str) -> list[float]:
    return _model().encode(f"query: {text}", normalize_embeddings=True, show_progress_bar=False).tolist()


def embed_for_similarity(texts: list[str]) -> list[list[float]]:
    """Symmetric embedding for comparing two free-text passages (e.g. eval
    scoring), as opposed to the asymmetric query/passage retrieval use above."""
    prefixed = [f"query: {t}" for t in texts]
    return _model().encode(prefixed, normalize_embeddings=True, show_progress_bar=False).tolist()
