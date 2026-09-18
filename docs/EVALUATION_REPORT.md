# Evaluation Report

## Method

`eval/dataset.json` holds 21 ground-truth questions against the Law on Electronic
Communications: 11 answerable in Armenian, 10 in English, 6 adversarial (4 asking
about a topic the law doesn't cover — GDPR-style data protection, 5G spectrum,
cybersecurity incident reporting, social-media content moderation — and 2 requiring
synthesis across multiple articles), comfortably above the assignment's minimums
(≥15 total, ≥5 AM, ≥5 EN, ≥3 adversarial).

`eval/run_benchmark.py` sends every question through the identical pipeline
(`rag/pipeline.answer_question`) once per provider — Gemini (Google), Groq (GroqCloud),
Mistral (Mistral AI), and Grok (xAI) — and scores each answer with `eval/metrics.py`.
Four providers rather than the assignment's minimum of three: the original three
(Gemini/Groq/Mistral) were chosen for having a genuine ongoing free tier; Grok was
added afterward since the assignment's example list names "Grok" specifically, and
"Groq" is a different, easily-confused company (see `docs/RAG_PIPELINE.md` §5 for the
full reasoning, including the caveat that xAI's API has historically required a funded
account rather than a true no-cost free tier).

| Metric | How it's computed |
|---|---|
| Citation accuracy | Regex-extracts cited article numbers from the answer; for factual/synthesis questions, correct = all expected articles are cited; for "not covered" questions, correct = nothing is cited |
| Hallucination rate | For factual questions: answer cites an article that wasn't even retrieved. For "not covered" questions: the model answered confidently instead of declining |
| Answer accuracy | Two automatic proxies, reported separately: (1) cosine similarity between the answer and the gold answer, via the same local multilingual embedder used for retrieval; (2) an LLM-judge (0/1/2 rubric) using Gemini as judge |
| Latency | Time-to-first-token and total wall-clock time per call, measured via each provider's streaming API |
| Token usage | Prompt + completion tokens, read from each provider's own usage field |
| Cost | Token usage × the published per-model rate in `providers/pricing.py` (captured 2026-09-17; see that file for source links) |
| Failure rate | Share of calls that errored after retries, classified as rate_limit / timeout / malformed_output / other |

## Benchmark results

**PENDING — requires real free-tier API keys.** Run:
```bash
docker compose run --rm build-index
docker compose run --rm benchmark
```
then paste the contents of `eval/results/summary_latest.json` into the table below
(one row per provider) and attach `eval/results/raw_latest.json` as the raw-data
deliverable.

| Provider | Model | Citation acc. | Hallucination rate | Embedding sim. | LLM-judge (0-1) | Avg TTFT (s) | Avg total (s) | Avg tokens (prompt/completion) | Total cost (est., 21 q) | Failure rate |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemini | gemini-2.5-flash | — | — | — | — | — | — | — | — | — |
| Groq | llama-3.3-70b-versatile | — | — | — | — | — | — | — | — | — |
| Mistral | mistral-small-latest | — | — | — | — | — | — | — | — | — |
| Grok | grok-4-fast | — | — | — | — | — | — | — | — | — |

## Recommendation

**PENDING** — to be written from the actual numbers above. Structure to fill in:
- Which model scored best on citation accuracy and lowest on hallucination (the two
  metrics that matter most for a regulatory/legal use case, where a wrong or invented
  citation is worse than a slow answer).
- Whether the fastest model is also acceptably accurate, or whether latency should be
  traded for correctness given this is an internal tool, not a customer-facing one.
- Any one provider's outright failures (rate limiting, malformed output) that would
  make it unsuitable regardless of accuracy.

## Trade-offs

- **Latency vs. accuracy**: Groq's inference is materially faster than Gemini/Mistral's
  hosted APIs by design (custom LPU hardware); whether that's worth a possible accuracy
  gap depends on the numbers above and on whether this tool is used interactively or in
  batch.
- **Armenian-language handling**: all four providers claim multilingual support, but
  quality on a lower-resource language like Armenian is not guaranteed to match their
  English performance — this is exactly why the eval set has a dedicated Armenian
  question set rather than assuming English results generalize.
- **Rate-limit / account reliability**: free-tier limits differ substantially by
  provider and change often; a provider that's fast and accurate but frequently
  rate-limited on free tier may still be the wrong standardization choice if the paid
  tier's limits or price don't scale the same way. Grok is a special case here: unlike
  the other three, xAI's API has historically needed a funded account rather than an
  ongoing no-cost tier, which by itself is a reason to prefer one of the other three for
  a "standardize on a free tier" recommendation, independent of its benchmark scores.

## Known limitations of this pipeline

- **Automatic accuracy scoring only.** Both accuracy proxies (embedding similarity,
  LLM-judge) are approximations, not human grading. The LLM-judge uses Gemini, itself
  one of the four benchmarked providers — a self-preference bias risk for Gemini's own
  row that a neutral judge model outside the comparison set would avoid.
- **Hallucination detection is heuristic.** "Cited an article that wasn't retrieved" and
  "declined vs. answered" are both regex/keyword-based, not a semantic fact-check
  against the retrieved text.
- **No re-ranking step.** Retrieval is hybrid (embeddings + BM25 + RRF) but has no
  cross-encoder re-ranking pass, which could improve precision on ambiguous questions.
- **Single-pass generation.** No self-critique, verification, or citation-checking loop
  before returning an answer — the system prompt asks the model to cite correctly and
  decline when unsure, but nothing enforces it after the fact.
- **One document.** The pipeline is built and tuned against one law; chunking/retrieval
  choices that work well for this document's structure aren't validated against
  differently-formatted legal texts.

## What I would do differently with more time

- Add a small human-graded subset (even 5-10 questions) to sanity-check the automatic
  accuracy proxies against actual legal-team judgment, and use a 4th, non-benchmarked
  model as the LLM-judge to remove the self-preference risk.
- Add a citation-verification pass: after generation, check that every cited article
  number actually appears in the retrieved context, and re-prompt or flag the answer if
  not, rather than only measuring this after the fact in the benchmark.
- Add a cross-encoder re-ranking step on top of the hybrid retriever for the handful of
  questions where BM25 and embeddings disagree.
- Expand the pricing table to track free-tier rate limits explicitly (requests/min,
  tokens/min per provider) as a first-class benchmark metric, not just cost.
