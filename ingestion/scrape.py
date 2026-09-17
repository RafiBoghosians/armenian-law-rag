"""Fetch the law's HTML from arlis.am and save it verbatim.

Run once (or re-run to refresh): python -m ingestion.scrape

The committed copy under data/raw/ is what the rest of the pipeline
actually reads, so a failed/blocked fetch here never breaks ingestion --
this script exists purely for reproducibility.
"""
import pathlib

import requests

SOURCE_URL = "https://www.arlis.am/hy/acts/1869"
OUT_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw" / "electronic_communications_law.html"


def fetch() -> str:
    resp = requests.get(
        SOURCE_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; converse-bank-rag-assessment/1.0)"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.text


def main() -> None:
    html = fetch()
    OUT_PATH.write_text(html, encoding="utf-8")
    print(f"Saved {len(html)} chars to {OUT_PATH}")


if __name__ == "__main__":
    main()
