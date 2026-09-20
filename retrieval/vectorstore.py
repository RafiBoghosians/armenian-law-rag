"""Chroma-backed vector store for the law's article chunks.

Chroma runs embedded (no separate DB process) and persists to disk --
matches the "minimal infra" spirit of a 7-day assessment. We compute
embeddings ourselves (retrieval/embeddings.py) and hand Chroma raw
vectors rather than letting it call an embedding API itself.

On the `metadata={"hnsw:space": "cosine"}` below: verified directly
against the collection's stored configuration (chroma_db/chroma.sqlite3
-> collections table) that this metadata key does NOT actually change
the real HNSW index space in chromadb==0.5.23 -- the internal config
always reports "l2" regardless. The documented fix (passing a
`configuration=CollectionConfiguration(...)` object instead of
`metadata=`) throws an internal serialization error in this version
when used with PersistentClient, so it isn't a viable workaround
either. Kept here anyway as intent-documentation, and harmless in
practice: retrieval/embeddings.py L2-normalizes every vector before it
reaches Chroma, and for unit-length vectors, ranking by L2 distance and
ranking by cosine similarity are mathematically identical (L2^2 = 2 -
2*cosine for unit vectors) -- so the actual search results are
cosine-equivalent regardless of which label the index reports.
"""
import functools
import pathlib

import chromadb
from chromadb.config import Settings

PERSIST_DIR = pathlib.Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION_NAME = "electronic_communications_law"


@functools.lru_cache(maxsize=1)
def _client():
    # one client per process, not one per query -- PersistentClient opens a
    # sqlite connection, and re-opening it on every retrieve() call (as
    # happened before this was cached) is pure overhead for no benefit
    return chromadb.PersistentClient(path=str(PERSIST_DIR), settings=Settings(anonymized_telemetry=False))


def get_collection():
    client = _client()
    return client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def rebuild(chunks: list[dict], embeddings: list[list[float]]) -> None:
    client = _client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[
            {
                "article_num": c["article_num"],
                "article_title": c["article_title"],
                "chapter_num": c["chapter_num"] or 0,
                "chapter_title": c["chapter_title"],
                "header": c["header"],
            }
            for c in chunks
        ],
    )


def query(query_embedding: list[float], top_k: int = 5) -> list[dict]:
    collection = get_collection()
    result = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    hits = []
    for i in range(len(result["ids"][0])):
        hits.append({
            "chunk_id": result["ids"][0][i],
            "text": result["documents"][0][i],
            "metadata": result["metadatas"][0][i],
            "distance": result["distances"][0][i],
        })
    return hits
