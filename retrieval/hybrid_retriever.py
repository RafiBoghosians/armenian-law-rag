"""Hybrid retrieval: embeddings + BM25, fused with reciprocal rank fusion.

Also special-cases an explicit article-number mention in the question
("Հոդված 42" / "article 42" / "42-րդ հոդված") by force-including that
article's chunk(s) -- a direct lookup like that is exactly the case
where semantic search is least reliable and a literal match is trivial
to get right, so there's no reason to leave it to chance.
"""
import json
import pathlib
import re

from retrieval import embeddings, vectorstore
from retrieval.bm25_index import Bm25Index

CHUNKS_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "processed" / "chunks.json"

ARTICLE_MENTION_RE = re.compile(
    r"(?:հոդված(?:ի)?\s*|article\s*)(\d+)|(\d+)[- ]?(?:րդ)?\s*հոդված",
    re.IGNORECASE | re.UNICODE,
)

RRF_K = 60


class HybridRetriever:
    def __init__(self):
        self._chunks_by_id = {c["chunk_id"]: c for c in json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))}
        self._bm25 = Bm25Index.load()

    def _explicit_article_chunk_ids(self, query: str) -> list[str]:
        nums = set()
        for m in ARTICLE_MENTION_RE.finditer(query):
            num = m.group(1) or m.group(2)
            if num:
                nums.add(int(num))
        return [cid for cid, c in self._chunks_by_id.items() if c["article_num"] in nums]

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        query_embedding = embeddings.embed_query(query)
        vector_hits = vectorstore.query(query_embedding, top_k=max(top_k, 8))
        bm25_hits = self._bm25.search(query, top_k=max(top_k, 8))

        rrf_scores: dict[str, float] = {}
        for rank, hit in enumerate(vector_hits):
            rrf_scores[hit["chunk_id"]] = rrf_scores.get(hit["chunk_id"], 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, hit in enumerate(bm25_hits):
            rrf_scores[hit["chunk_id"]] = rrf_scores.get(hit["chunk_id"], 0.0) + 1.0 / (RRF_K + rank + 1)

        # explicit article mentions get boosted straight to the top
        for chunk_id in self._explicit_article_chunk_ids(query):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0

        ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
        return [self._chunks_by_id[cid] for cid in ranked_ids if cid in self._chunks_by_id]
