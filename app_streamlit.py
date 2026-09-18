"""Minimal Streamlit UI: an Ask tab (live Q&A) and a Benchmark tab.

Calls the FastAPI service over HTTP rather than importing the pipeline
directly, so the UI and the RAG service stay genuinely decoupled --
the same /ask endpoint a curl call or the eval harness would use.
"""
import json
import os
import pathlib

import pandas as pd
import requests
import streamlit as st

from providers import ALL_PROVIDERS, FREE_TIER_PROVIDERS, PROVIDER_LABELS

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "eval" / "results"

st.set_page_config(page_title="Electronic Communications Law Q&A", layout="wide")
st.title("Law on Electronic Communications — Q&A")

ask_tab, benchmark_tab, about_tab = st.tabs(["Ask", "Benchmark", "About this pipeline"])

with ask_tab:
    st.caption("Ask in Armenian or English. Answers are grounded in the law's text and cite specific articles.")

    provider = st.radio("Model", ALL_PROVIDERS, format_func=lambda p: PROVIDER_LABELS[p], horizontal=True)
    question = st.text_area("Your question", placeholder="Օրինակ՝ Ի՞նչ է համընդհանուր ծառայությունը: / e.g. What is a universal service?")

    if st.button("Ask", type="primary") and question.strip():
        with st.spinner(f"Retrieving relevant articles and asking {provider}..."):
            try:
                resp = requests.post(f"{API_BASE_URL}/ask", json={"question": question, "provider": provider}, timeout=60)
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                st.error(f"Request failed: {exc}")
                data = None

        if data:
            if data["error_type"]:
                st.error(f"Provider error ({data['error_type']}): answer generation failed.")
            else:
                st.markdown(data["answer"])
                cols = st.columns(4)
                cols[0].metric("Latency (total)", f"{data['total_seconds']:.2f}s")
                cols[1].metric("Tokens (prompt/completion)", f"{data['prompt_tokens']}/{data['completion_tokens']}")
                cols[2].metric("Cost (est.)", f"${data['cost_usd']:.5f}")
                cols[3].metric("Cited articles", ", ".join(str(a) for a in data["cited_articles"]) or "none")

            with st.expander("Retrieved articles (context sent to the model)"):
                st.write(sorted(data["retrieved_articles"]))

with benchmark_tab:
    st.caption(
        "Runs the ground-truth eval set (eval/dataset.json) through the same RAG pipeline for the "
        f"{len(FREE_TIER_PROVIDERS)} providers with a genuine no-card free tier "
        f"({', '.join(PROVIDER_LABELS[p] for p in FREE_TIER_PROVIDERS)}). Mistral and Grok are also "
        "wired up (selectable in the Ask tab) but currently require a funded account, so they're excluded "
        "from the default benchmark run -- see docs/RAG_PIPELINE.md. A full live run can take a few "
        "minutes and is subject to each provider's rate limits -- loading the most recent precomputed run "
        "is usually faster for a demo."
    )

    summary_files = sorted(RESULTS_DIR.glob("summary_*.json"), reverse=True)
    col1, col2 = st.columns(2)
    run_live = col1.button("Run benchmark now (live API calls)")
    load_latest = col2.button("Load latest saved results", disabled=not summary_files)

    summary = None
    raw_rows = None

    if run_live:
        with st.spinner(f"Running eval set across {', '.join(FREE_TIER_PROVIDERS)}..."):
            from eval.run_benchmark import run, summarize
            raw_rows = run(FREE_TIER_PROVIDERS, judge_provider_name="gemini")
            summary = summarize(raw_rows)

    elif load_latest and summary_files:
        summary = json.loads((RESULTS_DIR / "summary_latest.json").read_text(encoding="utf-8"))
        raw_path = RESULTS_DIR / "raw_latest.json"
        raw_rows = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.exists() else None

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
   headings into structured records — articles are the law's natural citable unit.
2. **Chunking** (`ingestion/chunk.py`): one chunk per article; only unusually long
   articles are split, never mid-sentence and never across an article boundary.
3. **Retrieval** (`retrieval/`): a fixed local multilingual embedding model plus BM25
   keyword search, fused with reciprocal rank fusion — kept independent of the LLM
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
