"""Parse the raw arlis.am HTML into structured article records.

The law's own markup already gives us the atomic citable unit for free:
each article starts with a two-cell <table> ("Հոդված N." | title),
and chapters are marked by a centered "Գ Լ ՈՒ Խ N" paragraph. We walk
the document in order and bucket every paragraph under the article (and
chapter) it visually follows, rather than splitting on fixed size --
that's what lets every chunk carry a correct, precise citation later.

Run: python -m ingestion.parse
"""
import json
import pathlib
import re

from bs4 import BeautifulSoup

RAW_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw" / "electronic_communications_law.html"
OUT_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "processed" / "articles.json"

CHAPTER_RE = re.compile(r"Գ\s*Լ\s*ՈՒ\s*Խ\s*\.?\s*(\d+)", re.UNICODE)
SECTION_RE = re.compile(r"Բ\s*Ա\s*Ժ\s*Ի\s*Ն\s*\.?\s*(\d+)", re.UNICODE)
ARTICLE_RE = re.compile(r"Հոդված\s*(\d+)", re.UNICODE)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_html(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    root = soup.find("main") or soup

    articles: list[dict] = []
    current_chapter_num: int | None = None
    current_chapter_title = ""
    current: dict | None = None

    for el in root.find_all(["p", "table"]):
        # a <table> nested inside an already-consumed table would be
        # visited again by find_all; skip those to avoid double-counting
        if el.name == "table" and el.find_parent("table") is not None:
            continue

        text = _clean(el.get_text(" "))
        if not text:
            continue

        chapter_match = CHAPTER_RE.search(text) if el.name == "p" else None
        if chapter_match:
            current_chapter_num = int(chapter_match.group(1))
            # the chapter title is the italic/caps text on the same or
            # very next paragraph; strip the "ԳԼՈՒԽ N" marker itself
            title_part = CHAPTER_RE.sub("", text).strip(" . ")
            current_chapter_title = title_part
            continue

        if el.name == "p" and SECTION_RE.search(text):
            # a "Բաժին N" (Section) sub-heading -- structural noise, not
            # legal content, so it's dropped rather than leaking into
            # whichever article happens to be "current" at this point
            continue

        if el.name == "table":
            cells = [ _clean(td.get_text(" ")) for td in el.find_all("td") ]
            if not cells:
                continue
            article_match = ARTICLE_RE.search(cells[0])
            if not article_match:
                continue
            if current is not None:
                articles.append(current)
            current = {
                "article_num": int(article_match.group(1)),
                "article_title": cells[1] if len(cells) > 1 else "",
                "chapter_num": current_chapter_num,
                "chapter_title": current_chapter_title,
                "paragraphs": [],
            }
            continue

        # plain paragraph: body text of the current article (anything
        # before the first article, e.g. the law's own title block, is
        # front matter and isn't citable, so it's dropped)
        if current is not None:
            current["paragraphs"].append(text)

    if current is not None:
        articles.append(current)

    for a in articles:
        a["text"] = "\n".join(a["paragraphs"])
        del a["paragraphs"]

    return articles


def main() -> None:
    html = RAW_PATH.read_text(encoding="utf-8")
    articles = parse_html(html)
    OUT_PATH.write_text(json.dumps(articles, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Parsed {len(articles)} articles -> {OUT_PATH}")
    nums = [a["article_num"] for a in articles]
    gaps = [n for n in range(nums[0], nums[-1] + 1) if n not in nums]
    if gaps:
        print(f"WARNING: missing article numbers: {gaps}")


if __name__ == "__main__":
    main()
