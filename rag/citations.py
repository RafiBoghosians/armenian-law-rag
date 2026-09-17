"""Shared citation-extraction regex, used by both the live API and the eval harness."""
import re

CITATION_RE = re.compile(r"(?:Հոդված|Article)\s*(\d+)", re.IGNORECASE | re.UNICODE)


def extract_cited_articles(text: str | None) -> set[int]:
    if not text:
        return set()
    return {int(m) for m in CITATION_RE.findall(text)}
