"""One-shot pipeline: raw HTML -> articles -> chunks -> embeddings -> Chroma index.

Run: python scripts/build_index.py
(or: docker compose run --rm build-index)
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from ingestion.chunk import build_chunks
from ingestion.parse import OUT_PATH as ARTICLES_PATH
from ingestion.parse import RAW_PATH, parse_html
from ingestion.chunk import OUT_PATH as CHUNKS_PATH
from retrieval import embeddings, vectorstore


def main() -> None:
    html = RAW_PATH.read_text(encoding="utf-8")
    articles = parse_html(html)
    ARTICLES_PATH.write_text(json.dumps(articles, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Parsed {len(articles)} articles")

    chunks = build_chunks(articles)
    CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built {len(chunks)} chunks")

    print("Embedding chunks (first run downloads the multilingual-e5-base model)...")
    vectors = embeddings.embed_documents([c["embedding_text"] for c in chunks])

    vectorstore.rebuild(chunks, vectors)
    print(f"Indexed {len(chunks)} chunks into Chroma at {vectorstore.PERSIST_DIR}")


if __name__ == "__main__":
    main()
