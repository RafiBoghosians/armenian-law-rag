"""BM25 keyword index, complementing the embedding search.

Armenian is morphologically rich and this law leans on exact defined
terms and literal article-number references ("Հոդված 42") -- cases
where lexical overlap beats semantic similarity. BM25 gives cheap,
zero-training-data recall for exactly that.
"""
import json
import pathlib
import re

from rank_bm25 import BM25Okapi

CHUNKS_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "processed" / "chunks.json"

TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Bm25Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c["embedding_text"]) for c in chunks])

    @classmethod
    def load(cls) -> "Bm25Index":
        chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        return cls(chunks)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            {"chunk_id": self.chunks[i]["chunk_id"], "text": self.chunks[i]["text"], "score": float(scores[i])}
            for i in ranked
            if scores[i] > 0
        ]
