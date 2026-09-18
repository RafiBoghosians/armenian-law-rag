# Electronic Communications Law — RAG Q&A + Multi-Provider Benchmark

Converse Bank Applied AI Engineer assessment. A grounded, cited Q&A app over the
Armenian [Law on Electronic Communications](https://www.arlis.am/hy/acts/1869)
(Armenian and English), plus a Benchmark tab comparing three genuinely free-tier LLM
providers on the identical RAG pipeline: **Gemini** (Google), **Groq** (GroqCloud),
and **OpenRouter** (free model aggregator). Mistral and Grok (xAI) are also fully wired
up and selectable in the Ask tab, but excluded from the default benchmark since neither
currently works without a funded account — see `docs/RAG_PIPELINE.md` §5 for the full
story (including why Mistral, one of the original three, had to be swapped out mid
build).

See [`docs/RAG_PIPELINE.md`](docs/RAG_PIPELINE.md) for the architecture writeup and
[`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md) for benchmark results and
the model recommendation.

## Setup

1. Copy `.env.example` to `.env` and fill in free-tier API keys for the default trio:
   - Gemini: https://aistudio.google.com/apikey
   - Groq (GroqCloud): https://console.groq.com/keys
   - OpenRouter: https://openrouter.ai/settings/keys
   - (Optional) Mistral and/or Grok (xAI) if you've decided to fund one of those
     accounts — see the comments in `.env.example` for the current caveats on each.
2. Build the retrieval index (parses the law, embeds it, persists to Chroma):
   ```bash
   docker compose run --rm build-index
   ```
3. Start the app:
   ```bash
   docker compose up api app
   ```
4. Open http://localhost:8501 (Streamlit UI) — the FastAPI service is at
   http://localhost:8000 (docs at `/docs`).

To run the full benchmark from the command line instead of the Benchmark tab:
```bash
docker compose run --rm benchmark
```
Raw results land in `eval/results/raw_<timestamp>.json`, with a per-model summary in
`eval/results/summary_<timestamp>.json` (and `*_latest.json` symlinked copies).

## Repo layout

```
ingestion/    scrape -> parse -> chunk the law's HTML into citable article records
retrieval/    local multilingual embeddings + Chroma + BM25, fused (hybrid retrieval)
rag/          prompt templates + the retrieve -> assemble -> generate pipeline
providers/    provider-agnostic LLM interface, adapters for gemini/groq/openrouter/mistral/grok, pricing
eval/         ground-truth question set, scoring, benchmark runner
api/          FastAPI service (POST /ask)
app_streamlit.py   Ask tab + Benchmark tab
docs/         RAG pipeline design doc + evaluation report (source for the PDF deliverables)
```

## Suggested recording walkthrough (≤6 min)

1. (30s) One-sentence framing: internal Q&A assistant for regulatory/legal teams,
   grounded + cited answers over the Electronic Communications Law, benchmarked
   across 3 free-tier LLM providers (Gemini, Groq, OpenRouter).
2. (90s) Ask tab: ask one Armenian question and one English question live, point out
   the inline article citations and the retrieved-articles expander.
3. (30s) Ask an adversarial question (e.g. "what does this law say about GDPR?") and
   show the model declining instead of fabricating an answer.
4. (90s) Benchmark tab: load the latest saved results, walk through the metrics table
   and charts (latency, citation accuracy, cost), state the recommendation.
5. (60s) Briefly point at the code for each pipeline stage (ingestion -> retrieval ->
   generation) referenced in `docs/RAG_PIPELINE.md`, to preempt architecture questions.

## Known constraints

- Real API keys are required for a live demo/benchmark run; none are committed
  (`.env` is gitignored — see `.env.example`).
- Free-tier rate limits mean a live "Run benchmark now" click in the UI can be slow
  or hit transient failures; the CLI runner and the "Load latest saved results"
  button exist so a demo doesn't depend on providers being fast at that moment.
