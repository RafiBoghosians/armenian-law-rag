# Electronic Communications Law: RAG Q&A + Multi-Provider Benchmark

Converse Bank Applied AI Engineer assessment. A grounded, cited Q&A app over the
Armenian [Law on Electronic Communications](https://www.arlis.am/hy/acts/1869)
(Armenian and English), plus a Benchmark tab comparing three genuinely free-tier LLM
providers on the identical RAG pipeline: **Gemini** (Google), **Groq** (GroqCloud),
and **OpenRouter** (free model aggregator). Mistral and Grok (xAI) are also fully wired
up and selectable in the Ask tab, but excluded from the default benchmark since neither
currently works without a funded account, see `docs/RAG_PIPELINE.md` §5 for the full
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
     accounts, see the comments in `.env.example` for the current caveats on each.
2. Build the retrieval index (parses the law, embeds it, persists to Chroma):
   ```bash
   docker compose run --rm build-index
   ```
3. Start the app:
   ```bash
   docker compose up api app
   ```
4. Open http://localhost:8501 (Streamlit UI). The FastAPI service is at
   http://localhost:8000 (docs at `/docs`).

To run the full benchmark from the command line instead of the Benchmark tab:
```bash
docker compose run --rm benchmark
```
Raw results land in `eval/results/raw_<timestamp>.json`, with a per-model summary in
`eval/results/summary_<timestamp>.json` (and `*_latest.json` copies).

## Repo layout

```
ingestion/    scrape -> parse -> chunk the law's HTML into citable article records
retrieval/    local multilingual embeddings + Chroma + BM25, fused (hybrid retrieval)
rag/          prompt templates + the retrieve -> assemble -> generate pipeline
providers/    provider-agnostic LLM interface, adapters for gemini/groq/openrouter/mistral/grok, pricing
eval/         ground-truth question set, scoring, benchmark runner
api/          FastAPI service (POST /ask, POST /feedback), audit + feedback logging
app_streamlit.py   Ask tab + Benchmark tab
docs/         RAG pipeline design doc + evaluation report (source for the PDF deliverables)
```

## Demo questions

Three questions to try on the **Ask** tab with **Groq** selected. The first two come
from `eval/dataset.json`; the third is built to trigger the live grounding check.

1. English, factual (`eval/dataset.json` id `q09`):
   `What confidentiality obligation do operators have toward customer information?`
2. Armenian, adversarial (`eval/dataset.json` id `q18`):
   `Ի՞նչ է սահմանում այս օրենքը անձնական տվյալների պաշտպանության մասին՝ GDPR-ի պահանջներին համապատասխան:`
3. English, not in the eval set, built to reliably reproduce the grounding check
   (Article 61 references Article 63 by name, but Article 63 itself isn't retrieved,
   so the model cites it anyway and the app flags the ungrounded citation live):
   `What penalties or sanctions apply to an operator that violates its licensing conditions under this law?`

## Known constraints

- Citation detection matches "Article 49" and "Հոդված 49", but not lists such as
  "Articles 47 and 54" or the form "49-րդ հոդված", so both the live grounding check
  and the citation metric can miss those.
- Real API keys are required for a live demo/benchmark run; none are committed
  (`.env` is gitignored, see `.env.example`).
- Free-tier rate limits mean a live "Run benchmark now" click in the UI can be slow
  or hit transient failures; the CLI runner and the "Load latest saved results"
  button exist so a demo doesn't depend on providers being fast at that moment.
