"""Shared citation-extraction regex, used by both the live API and the eval harness."""
import re

CITATION_RE = re.compile(r"(?:Հոդված|Article)\s*(\d+)", re.IGNORECASE | re.UNICODE)


def extract_cited_articles(text: str | None) -> set[int]:
    if not text:
        return set()
    return {int(m) for m in CITATION_RE.findall(text)}


def ungrounded_citations(text: str | None, retrieved_articles: set[int]) -> list[int]:
    """Article numbers the answer cites that weren't in the context it was given --
    a real-time version of the same check eval/metrics.py uses for benchmark scoring,
    applied to every live /ask call instead of only after the fact. This is the basic
    feedback loop the pipeline was missing: previously a hallucinated citation was
    only ever noticed if someone happened to run a benchmark and read the row -- now
    every live answer checks itself, on the spot, every time."""
    return sorted(extract_cited_articles(text) - retrieved_articles)
