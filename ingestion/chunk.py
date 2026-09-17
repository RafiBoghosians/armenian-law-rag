"""Turn parsed articles into retrieval chunks.

One chunk per article by default -- articles are already the law's
citable unit, so this is the natural chunk boundary and needs no
overlap heuristics. Only the few unusually long articles get split
into paragraph-aligned sub-chunks (each still tagged with the same
article number/title) purely to keep embedding/context sizes sane;
the split never crosses an article boundary.

Run: python -m ingestion.chunk
"""
import json
import pathlib

ARTICLES_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "processed" / "articles.json"
OUT_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "processed" / "chunks.json"

# Above this many characters, split an article's paragraphs into
# roughly-balanced sub-chunks instead of embedding it as one block.
MAX_CHUNK_CHARS = 2500


def _split_paragraphs(paragraphs: list[str], max_chars: int) -> list[str]:
    parts, buf, buf_len = [], [], 0
    for p in paragraphs:
        if buf and buf_len + len(p) > max_chars:
            parts.append("\n".join(buf))
            buf, buf_len = [], 0
        buf.append(p)
        buf_len += len(p)
    if buf:
        parts.append("\n".join(buf))
    return parts


def build_chunks(articles: list[dict]) -> list[dict]:
    chunks = []
    for article in articles:
        text = article["text"]
        header = f"Հոդված {article['article_num']}. {article['article_title']}"
        if len(text) <= MAX_CHUNK_CHARS:
            parts = [text]
        else:
            paragraphs = text.split("\n")
            parts = _split_paragraphs(paragraphs, MAX_CHUNK_CHARS)

        for i, part in enumerate(parts):
            chunk_id = f"art{article['article_num']}"
            if len(parts) > 1:
                chunk_id += f"-{i + 1}"
            chunks.append({
                "chunk_id": chunk_id,
                "article_num": article["article_num"],
                "article_title": article["article_title"],
                "chapter_num": article["chapter_num"],
                "chapter_title": article["chapter_title"],
                "part_index": i + 1,
                "part_count": len(parts),
                "header": header,
                "text": part,
                "embedding_text": f"{header}\n{part}",
            })
    return chunks


def main() -> None:
    articles = json.loads(ARTICLES_PATH.read_text(encoding="utf-8"))
    chunks = build_chunks(articles)
    OUT_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    multi = sum(1 for c in chunks if c["part_count"] > 1)
    print(f"Built {len(chunks)} chunks from {len(articles)} articles ({multi} sub-chunks from long articles) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
