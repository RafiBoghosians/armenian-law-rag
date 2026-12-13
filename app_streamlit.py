"""Minimal Streamlit UI: an Ask tab (live Q&A) and a Benchmark tab.

Calls the FastAPI service over HTTP rather than importing the pipeline
directly, so the UI and the RAG service stay genuinely decoupled --
the same /ask endpoint a curl call or the eval harness would use.
"""
import json
import os
import pathlib
import re
from datetime import datetime

import pandas as pd
import requests
import streamlit as st

from providers import ALL_PROVIDERS, FREE_TIER_PROVIDERS, PROVIDER_LABELS

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "eval" / "results"

RUN_TS_RE = re.compile(r"^raw_(\d{8}T\d{6}Z)\.json$")


def list_runs() -> list[str]:
    """Timestamps of every saved run (not the 'latest' duplicate), newest first."""
    timestamps = [m.group(1) for f in RESULTS_DIR.glob("raw_*.json") if (m := RUN_TS_RE.match(f.name))]
    return sorted(timestamps, reverse=True)


def format_run_label(ts: str) -> str:
    dt = datetime.strptime(ts, "%Y%m%dT%H%M%SZ")
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def load_run(ts: str) -> tuple[dict, list[dict]]:
    summary = json.loads((RESULTS_DIR / f"summary_{ts}.json").read_text(encoding="utf-8"))
    raw_rows = json.loads((RESULTS_DIR / f"raw_{ts}.json").read_text(encoding="utf-8"))
    return summary, raw_rows


def load_combined(timestamps: list[str]) -> tuple[dict, list[dict]]:
    """Pool every question/answer row from every saved run and recompute summary
    stats over the combined set -- e.g. two 21-question runs on different days
    become one 42-question sample per provider, which is a sturdier read on a
    provider's real accuracy than either single day alone (and, for a provider
    that failed entirely on one of the days, an honest reminder of that too)."""
    from eval.run_benchmark import summarize

    all_rows = []
    for ts in timestamps:
        _, rows = load_run(ts)
        all_rows.extend(rows)
    return summarize(all_rows), all_rows

st.set_page_config(page_title="Electronic Communications Law Q&A", layout="wide")
st.title("Law on Electronic Communications: Q&A")

ask_tab, benchmark_tab, about_tab = st.tabs(["Ask", "Benchmark", "About this pipeline"])

with ask_tab:
    st.caption("Ask in Armenian or English. Answers are grounded in the law's text and cite specific articles.")

    provider = st.radio("Model", ALL_PROVIDERS, format_func=lambda p: PROVIDER_LABELS[p], horizontal=True)
    question = st.text_area("Your question", placeholder="Օրինակ՝ Ի՞նչ է համընդհանուր ծառայությունը: / e.g. What is a universal service?")

    if "last_answer" not in st.session_state:
        st.session_state.last_answer = None
    if "feedback_vote" not in st.session_state:
        st.session_state.feedback_vote = None

    if st.button("Ask", type="primary") and question.strip():
        with st.spinner(f"Retrieving relevant articles and asking {provider}..."):
            try:
                resp = requests.post(f"{API_BASE_URL}/ask", json={"question": question, "provider": provider}, timeout=60)
                resp.raise_for_status()
                st.session_state.last_answer = resp.json()
                st.session_state.feedback_vote = None
            except Exception as exc:
                st.error(f"Request failed: {exc}")
                st.session_state.last_answer = None

    data = st.session_state.last_answer
    if data:
        if data["error_type"]:
            st.error(f"Provider error ({data['error_type']}): answer generation failed.")
        else:
            if data["ungrounded_citations"]:
                st.warning(
                    f"⚠️ This answer cites Article(s) {', '.join(str(a) for a in data['ungrounded_citations'])}, "
                    "but that article wasn't in the text retrieved for this question. The model may have recalled "
                    "it from training data rather than the source provided here. Verify before relying on it."
                )
            st.markdown(data["answer"])
            cols = st.columns(4)
            cols[0].metric("Latency (total)", f"{data['total_seconds']:.2f}s")
            cols[1].metric("Tokens (prompt/completion)", f"{data['prompt_tokens']}/{data['completion_tokens']}")
            cols[2].metric("Cost (est.)", f"${data['cost_usd']:.5f}")
            cols[3].metric("Cited articles", ", ".join(str(a) for a in data["cited_articles"]) or "none")

            st.caption("Was this answer good? This is the actual human feedback signal, logged separately from the automated grounding check above.")
            if st.session_state.feedback_vote:
                st.caption(f"Feedback recorded: {'👍 good' if st.session_state.feedback_vote == 'up' else '👎 bad'}")
            else:
                fb_cols = st.columns([1, 1, 6])
                vote = None
                if fb_cols[0].button("👍 Good answer"):
                    vote = "up"
                if fb_cols[1].button("👎 Bad answer"):
                    vote = "down"
                if vote:
                    payload = {k: data[k] for k in ("request_id", "question", "provider", "model", "answer")}
                    try:
                        requests.post(f"{API_BASE_URL}/feedback", json={**payload, "vote": vote}, timeout=10).raise_for_status()
                    except Exception as exc:
                        st.error(f"Could not record feedback: {exc}")
                    else:
                        st.session_state.feedback_vote = vote
                        st.rerun()

        with st.expander("Retrieved articles (context sent to the model)"):
            st.caption(f"Articles: {', '.join(str(a) for a in sorted(data['retrieved_articles']))}")
            st.text(data["retrieved_context"])

with benchmark_tab:
    st.caption(
        "Runs the ground-truth eval set (eval/dataset.json) through the same RAG pipeline for the "
        f"{len(FREE_TIER_PROVIDERS)} providers with a genuine no-card free tier "
        f"({', '.join(PROVIDER_LABELS[p] for p in FREE_TIER_PROVIDERS)}). Mistral and Grok are also "
        "wired up (selectable in the Ask tab) but currently require a funded account, so they're excluded "
        "from the default benchmark run -- see docs/RAG_PIPELINE.md. A full live run can take a few "
        "minutes and is subject to each provider's rate limits -- viewing a saved run, or the combined "
        "view pooling every saved run, is usually faster for a demo and (for the combined view) more "
        "statistically solid than any single day's 21 questions."
    )

    run_timestamps = list_runs()
    view_options = ["Run new benchmark"]
    if len(run_timestamps) > 1:
        view_options.append(f"Combined ({len(run_timestamps)} runs pooled)")
    view_options += [f"{format_run_label(ts)}" for ts in run_timestamps]

    view = st.selectbox("View", view_options, index=1 if len(view_options) > 1 else 0)

    summary = None
    raw_rows = None

    if view == "Run new benchmark":
        if st.button("Run benchmark now (live API calls)"):
            with st.spinner(f"Running eval set across {', '.join(FREE_TIER_PROVIDERS)}..."):
                from eval.run_benchmark import run, summarize
                raw_rows = run(FREE_TIER_PROVIDERS, judge_provider_name="gemini")
                summary = summarize(raw_rows)

    elif view.startswith("Combined"):
        summary, raw_rows = load_combined(run_timestamps)
        st.caption(
            "Pooling all " + str(len(run_timestamps)) + " saved runs ("
            + ", ".join(format_run_label(ts) for ts in reversed(run_timestamps)) + ") -- "
            "each provider's row below is computed across every question from every run it appears in, "
            "not just the most recent one. Note: if a provider's default model changed between runs "
            "(see docs/EVALUATION_REPORT.md), this pools across model versions, not just across days -- "
            "check the individual per-run views if that distinction matters for what you're reading."
        )

    else:
        ts = run_timestamps[[format_run_label(t) for t in run_timestamps].index(view)]
        summary, raw_rows = load_run(ts)
        st.caption(f"Showing the single run from {view}.")

    if summary:
        df = pd.DataFrame(summary).T
        df.index.name = "provider"
        st.subheader("Per-model metrics")
        st.dataframe(df, use_container_width=True)

        chart_cols = st.columns(3)
        chart_cols[0].bar_chart(df["avg_total_seconds"])
        chart_cols[0].caption("Avg total latency (s)")
        chart_cols[1].bar_chart(df["citation_accuracy"])
        chart_cols[1].caption("Citation accuracy")
        chart_cols[2].bar_chart(df["total_cost_usd"])
        chart_cols[2].caption("Total cost (USD, at paid rates)")

    if raw_rows:
        with st.expander("Raw per-question results"):
            st.dataframe(pd.DataFrame(raw_rows), use_container_width=True)

with about_tab:
    st.markdown(
        """
This app answers questions about the Armenian **Law on Electronic Communications**
using retrieval-augmented generation:

1. **Ingestion** (`ingestion/`): the law's HTML is parsed by its own article/chapter
   headings into structured records, since articles are the law's natural citable unit.
2. **Chunking** (`ingestion/chunk.py`): one chunk per article; only unusually long
   articles are split, never mid-sentence and never across an article boundary.
3. **Retrieval** (`retrieval/`): a fixed local multilingual embedding model plus BM25
   keyword search, fused with reciprocal rank fusion, kept independent of the LLM
   providers being benchmarked so retrieval quality can't bias the comparison.
4. **Context assembly** (`rag/prompt_templates.py`): retrieved chunks are deduped,
   re-ordered by article number, and capped to a character budget.
5. **Generation** (`providers/`): a provider-agnostic interface with adapters for five
   providers, each returning uniform latency/token/cost/error data. The Benchmark tab
   defaults to the three with a genuine no-card free tier -- Gemini (Google), Groq
   (GroqCloud), and OpenRouter (a free-model aggregator). Mistral (Mistral AI) and Grok
   (xAI) are still selectable here in the Ask tab, but both currently require a funded
   account, so they're excluded from the default benchmark run. Note Groq and Grok are
   unrelated companies despite the near-identical name.

See `docs/RAG_PIPELINE.md` for the full design rationale and `docs/EVALUATION_REPORT.md`
for the benchmark results and recommendation.
"""
    )
