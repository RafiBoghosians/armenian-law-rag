"""Chroma-backed vector store for the law's article chunks.

Chroma runs embedded (no separate DB process) and persists to disk --
matches the "minimal infra" spirit of a 7-day assessment. We compute
embeddings ourselves (retrieval/embeddings.py) and hand Chroma raw
vectors rather than letting it call an embedding API itself.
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
