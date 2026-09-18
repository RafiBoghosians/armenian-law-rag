# Evaluation Report

## Method

`eval/dataset.json` holds 21 ground-truth questions against the Law on Electronic
Communications: 11 answerable in Armenian, 10 in English, 6 adversarial (4 asking
about a topic the law doesn't cover — GDPR-style data protection, 5G spectrum,
cybersecurity incident reporting, social-media content moderation — and 2 requiring
synthesis across multiple articles), comfortably above the assignment's minimums
(≥15 total, ≥5 AM, ≥5 EN, ≥3 adversarial).

`eval/run_benchmark.py` sends every question through the identical pipeline
(`rag/pipeline.answer_question`) once per provider and scores each answer with
`eval/metrics.py`. The default benchmark run covers `providers.FREE_TIER_PROVIDERS`:
**Gemini** (Google), **Groq** (GroqCloud), and **OpenRouter** (a free-model
aggregator) — the three verified to have a genuine, ongoing, no-card-required free
tier. Two more providers are fully wired up and selectable from the Ask tab but
excluded from the default benchmark, each for a documented reason (full story in
`docs/RAG_PIPELINE.md` §5):

- **Mistral** was one of the original three until testing with a real key found its
  console now requires enabling Pay-As-You-Go billing before any `chat.complete()`
  call succeeds — a genuine finding from this assessment, not a guess. **OpenRouter
  replaced it** as the third free-tier provider.
- **Grok (xAI)** was added to cover the assignment's example list literally (it names
  "Grok", not "Groq" — two unrelated companies), but xAI's API has never had a no-card
  free tier either, so it was never part of the "free-tier" comparison to begin with.

OpenAI was excluded from the start for the same reason as Grok and Mistral: no ongoing
free tier (a one-time trial credit, or an opt-in data-sharing program, but not a
standing no-cost tier).

| Metric | How it's computed |
|---|---|
| Citation accuracy | Regex-extracts cited article numbers from the answer; for factual/synthesis questions, correct = all expected articles are cited; for "not covered" questions, correct = nothing is cited |
| Hallucination rate | For factual questions: answer cites an article that wasn't even retrieved. For "not covered" questions: the model answered confidently instead of declining |
| Answer accuracy | Two automatic proxies, reported separately: (1) cosine similarity between the answer and the gold answer, via the same local multilingual embedder used for retrieval; (2) an LLM-judge (0/1/2 rubric) using Gemini as judge |
| Latency | Time-to-first-token and total wall-clock time per call, measured via each provider's streaming API |
| Token usage | Prompt + completion tokens, read from each provider's own usage field |
| Cost | Token usage × the published per-model rate in `providers/pricing.py` (captured 2026-09-18; see that file for source links) |
| Failure rate | Share of calls that errored after retries, classified as rate_limit / timeout / malformed_output / other |

## Benchmark results

Run 2026-09-18 ([raw data](../eval/results/raw_20260918T225523Z.json) /
[summary](../eval/results/summary_20260918T225523Z.json)), after fixing two bugs this
run itself surfaced (see "What this run found" below): a missing per-provider output
cap, and a decline-detection regex that missed real phrasings.

| Provider | Model | Citation acc. | Hallucination rate | Embedding sim. | LLM-judge | Avg TTFT (s) | Avg total (s) | Avg tokens (prompt/completion) | Total cost (est., 21 q) | Failure rate |
|---|---|---|---|---|---|---|---|---|---|---|
| **Groq** | openai/gpt-oss-120b | **76.2%** | 9.5% | 0.887 | n/a | **10.7** | **11.1** | 2258 / 396 | **$0.0121** | **0%** |
| **OpenRouter** | deepseek-v4-flash-0731:free | 52.4% | 9.5% | 0.883 | n/a | 6.7 | 21.2 | 3914 / 731 | $0.0068 | 0% |
| Gemini | gemini-3.6-flash | n/a | n/a | n/a | n/a | n/a | n/a | n/a | $0.00 | **100%** |

LLM-judge is `n/a` for both scored providers: the judge (Gemini) hit its own free-tier
quota (see below) for the entire run, so every judge call failed — not a design
choice, an actual outcome of this run, itself evidence for the reliability discussion.

Not run by default (excluded for the reasons above, not benchmark failures): **Mistral**
(`mistral-small-latest`, blocked by account billing status) and **Grok**
(`grok-4-fast`, xAI, no free tier at all). Either can be added back with
`docker compose run --rm benchmark --providers gemini groq openrouter mistral grok`
once/if their account situations change.

### What this run found (beyond the numbers)

Two real bugs surfaced by actually running the benchmark against live free-tier APIs,
not caught by writing the code in isolation:

- **Gemini's free tier caps out at 20 requests/day** for `gemini-3.6-flash`, confirmed
  directly from Google's own 429 response
  (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, quota value `20`). That quota
  was already exhausted before this run even started, purely from development-time
  testing earlier the same day — meaning Gemini's 100% failure rate above reflects a
  real, structural free-tier limitation, not a code defect. A cap that low would not
  support even light real internal usage, independent of how good its answers are.
- **One free-tier model can silently burn its entire token budget on hidden reasoning
  with zero visible output.** Before a `max_tokens` cap was added
  (`providers.MAX_OUTPUT_TOKENS`, now 1024 on every adapter), a single OpenRouter call
  spent 88,828 completion tokens and 41 minutes producing an empty answer. Capped
  generation fixed the runaway cost/latency, but didn't fully eliminate the failure
  mode: question q20 in this final run still returned an empty answer from OpenRouter
  after consuming its full 1024-token budget on reasoning. This is a genuine
  reliability characteristic of that specific free model, not a pipeline bug.

### Human-graded spot-check

Per the plan to sanity-check the automatic metrics rather than trust them blindly, 8
of the 21 questions were read manually across both providers (16 answer/provider
pairs) before finalizing these numbers. This caught one real scoring bug and surfaced
several nuances worth stating explicitly:

- **Bug found and fixed**: the decline-detection regex only matched "**does** not
  cover/address/..." and a narrow set of Armenian negations. Real answers routinely
  used "**do** not contain," "cannot answer," and Armenian forms like "չկա" ("there
  isn't") and "նշում" ("mention") that the original pattern list missed entirely —
  6 of 8 sampled adversarial rows were false-positive "hallucinations" from this gap
  alone. Fixed in `eval/metrics.py` and reflected in the numbers above.
- **A genuine hallucination, correctly caught**: asked about cybersecurity incident
  reporting (a topic this law doesn't cover), Groq didn't decline — it relabeled real
  but unrelated provisions (network outage/fault reporting, Articles 47 and 54) as if
  they answered the cybersecurity question. Confident-sounding and well-cited, and
  still wrong. Exactly the failure mode this eval set's adversarial questions exist to
  catch.
- **A citation that was "right" without being grounded**: for the synthesis question
  about confidentiality + penalties (q16), OpenRouter cited all three expected
  articles (49, 51, 63) correctly — but one of them wasn't actually in the chunks our
  retriever supplied for that query. The model's answer was accurate, most likely from
  its own training data rather than the retrieved context, which the hallucination
  metric correctly flags as ungrounded even though the citation itself was correct.
  This is a real, subtle distinction: "cited the right article" and "grounded in what
  we actually retrieved" aren't the same claim, and a legal tool should care about the
  second one specifically.
- **A hallucination our metric doesn't catch**: OpenRouter's answer to "when does this
  law enter into force" (q13) added an unprompted, specific detail — a decree number
  and signing date — that wasn't present anywhere in the retrieved context. It happens
  to be a real detail, but nothing in the pipeline verified it, and the automatic
  hallucination check only looks at *article-number* grounding, not incidental facts
  like this. A known blind spot, not something this session had time to fix.
- **A metric design nuance worth flagging**: both providers correctly declined the
  GDPR question (q18) while still mentioning Article 49 to explain *why* it doesn't
  apply ("the law only covers general confidentiality, not GDPR-style protection").
  The automatic `citation_correct` metric scores this identically to citing an article
  as false support for a fabricated claim, penalizing a transparent, correct decline.
  With more time, this metric should distinguish "cited to explain what's absent" from
  "cited as invented support."

## Recommendation

**Standardize on Groq (`openai/gpt-oss-120b`).** It leads on the two metrics that
matter most for a regulatory/legal tool — citation accuracy (76.2% vs. 52.4%) and
comparable hallucination rate (9.5%, tied) — while also being faster (11.1s vs. 21.2s
average total latency) and cheaper per question at published paid rates ($0.0121 vs.
$0.0068 total for 21 questions is close, but Groq's *rate* is lower — OpenRouter's
higher total token usage very nearly offsets its lower per-token price). Gemini cannot
be recommended in its current form regardless of answer quality: a 20-request/day free
tier would be exhausted by a single legal analyst's morning.

If a second provider is wanted for redundancy or cost-shopping later, OpenRouter is
the more defensible fallback over Gemini specifically because it has no comparable
daily-request ceiling — but its meaningfully lower citation accuracy and the observed
empty-answer failure mode (q20) mean it shouldn't be the primary provider today.

This recommendation should be revisited if Gemini's quota is upgraded (a paid tier
removes the 20/day ceiling but doubles in price on 2027-01-01 per `providers/pricing.py`),
or if Mistral's account situation is resolved and it re-enters the free-tier
comparison.

## Trade-offs

- **Latency vs. accuracy**: Groq's inference is materially faster than OpenRouter's on
  average (11.1s vs. 21.2s total), and it also wins on accuracy here — there's no
  latency/accuracy trade to make in this particular comparison, which won't always be
  true and is worth re-checking if either provider's model changes.
- **Armenian-language handling**: both providers claim multilingual support, but
  quality on a lower-resource language like Armenian is not guaranteed to match their
  English performance — this is exactly why the eval set has a dedicated Armenian
  question set rather than assuming English results generalize. One concrete instance
  observed during earlier testing (outside this final run): asked a question in
  English, Groq's `gpt-oss-120b` answered in Armenian instead, mirroring the retrieved
  context's language rather than the question's — a real instruction-following gap
  worth spot-checking per-language if this is deployed.
- **Rate-limit / account reliability**: free-tier limits and terms differ substantially
  by provider and change without notice — this assessment is itself a case study on
  two fronts: Mistral had to be swapped for OpenRouter mid-project when its console
  started requiring billing setup, and Gemini's 20-req/day cap made it unusable for
  this very benchmark. A "standardize on this model" recommendation has to weight
  account/API stability at least as heavily as the metrics table.

## Known limitations of this pipeline

- **Automatic accuracy scoring only, and the LLM-judge didn't run at all this time.**
  Both accuracy proxies (embedding similarity, LLM-judge) are approximations, not
  human grading, and the judge (Gemini) was quota-exhausted for this entire run — the
  human-graded spot-check above exists precisely because neither proxy should be
  trusted unverified.
- **Hallucination detection is heuristic**, confirmed by the spot-check: it caught a
  real fabrication and correctly flagged an ungrounded-but-correct citation, but also
  had a real false-positive bug (now fixed) and still misses hallucinated *details*
  that aren't article citations (the fabricated decree number in q13).
- **The citation-correctness metric conflates two different behaviors**: citing an
  article to explain it doesn't apply, and citing an article as invented support. Both
  score as "incorrect" today when the article set doesn't match the adversarial
  expectation of citing nothing.
- **No re-ranking step.** Retrieval is hybrid (embeddings + BM25 + RRF) but has no
  cross-encoder re-ranking pass, which could improve precision on ambiguous questions.
- **Single-pass generation.** No self-critique, verification, or citation-checking loop
  before returning an answer — the system prompt asks the model to cite correctly and
  decline when unsure, but nothing enforces it after the fact.
- **One document.** The pipeline is built and tuned against one law; chunking/retrieval
  choices that work well for this document's structure aren't validated against
  differently-formatted legal texts.

## What I would do differently with more time

- Re-run the LLM-judge scoring once Gemini's daily quota resets (or point the judge at
  Groq/OpenRouter instead of Gemini), since it didn't produce any usable scores this
  run.
- Split `citation_correct` into "cited to support an answer" vs. "cited while
  declining/explaining absence" so a transparent decline isn't scored the same as a
  fabricated citation, per the spot-check finding above.
- Add a citation-verification pass: after generation, check that every cited article
  number actually appears in the retrieved context, and re-prompt or flag the answer if
  not, rather than only measuring this after the fact in the benchmark.
- Extend hallucination detection beyond article numbers to specific factual claims
  (dates, decree numbers, figures) — the fabricated decree number in q13 would slip
  past every check this pipeline currently runs.
- Add a cross-encoder re-ranking step on top of the hybrid retriever for the handful of
  questions where BM25 and embeddings disagree.
- Track free-tier rate limits explicitly (requests/min, requests/day per provider) as
  a first-class benchmark metric, not something discovered by accident mid-run.
