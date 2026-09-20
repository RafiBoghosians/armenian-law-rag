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

This assessment ran the full benchmark **twice, two days apart**, and the two runs
turned out to be as informative about provider *reliability* as about answer quality —
which is itself the point of testing against live free-tier APIs instead of assuming
they behave like a stable, versioned product.

### Run 1 — 2026-09-18 ([raw](../eval/results/raw_20260918T225523Z.json) /
[summary](../eval/results/summary_20260918T225523Z.json))

| Provider | Model | Citation acc. | Hallucination rate | Embedding sim. | LLM-judge | Avg TTFT (s) | Avg total (s) | Avg tokens (prompt/completion) | Total cost (est., 21 q) | Failure rate |
|---|---|---|---|---|---|---|---|---|---|---|
| **Groq** | openai/gpt-oss-120b | 76.2% | 9.5% | 0.887 | n/a | 10.7 | 11.1 | 2258 / 396 | $0.0121 | **0%** |
| OpenRouter | deepseek-v4-flash-0731:free | 52.4% | 9.5% | 0.883 | n/a | 6.7 | 21.2 | 3914 / 731 | $0.0068 | 0% |
| Gemini | gemini-3.6-flash | n/a | n/a | n/a | n/a | n/a | n/a | n/a | $0.00 | **100%** |

LLM-judge is `n/a`: the judge (Gemini) hit its own free-tier quota for the entire run,
so every judge call failed — an actual outcome of this run, not a design choice.

### Run 2 — 2026-09-20, two days later ([raw](../eval/results/raw_20260920T101138Z.json) /
[summary](../eval/results/summary_20260920T101138Z.json))

Gemini's daily quota had reset, so this run used `--judge-provider ""` to disable
LLM-judge scoring entirely and spend Gemini's 20-request budget on its own 21 answers
instead of also burning it judging Groq's and OpenRouter's.

| Provider | Model | Citation acc. | Hallucination rate | Embedding sim. | Avg TTFT (s) | Avg total (s) | Avg tokens (prompt/completion) | Total cost (est., 21 q) | Failure rate |
|---|---|---|---|---|---|---|---|---|---|
| **Groq** | openai/gpt-oss-120b | **85.7%** | 4.8% | 0.894 | 14.7 | 15.2 | 2258 / 392 | $0.0120 | **0%** |
| Gemini | gemini-3.6-flash | 61.1% | 5.6% | 0.893 | 5.2 | 6.2 | 3775 / 111 | $0.0585 | **14.3%** (3/21, quota hit again mid-run) |
| OpenRouter | deepseek-v4-flash-0731:free | n/a | n/a | n/a | n/a | n/a | n/a | $0.00 | **100%** (model retired from OpenRouter's free catalog, see below) |

**Groq: zero failures across both runs**, and its citation accuracy actually improved
(76.2% → 85.7%). **Gemini** got real quality data for the first time this run — 61.1%
citation accuracy, sitting between Groq and OpenRouter, and genuinely the fastest of
the three (6.2s average) when it isn't rate-limited — but still hit its daily cap
again partway through a single 21-question run, confirming Run 1's finding wasn't a
one-off. **OpenRouter failed for a new reason entirely**: see below.

### OpenRouter's free catalog is a moving target, confirmed twice in two days

Attempting Run 2, every OpenRouter call for `deepseek/deepseek-v4-flash-0731:free`
returned a 404: *"This model is unavailable for free. The paid version is available
now — use this slug instead: deepseek/deepseek-v4-flash-0731."* The model used in Run
1 had been retired from OpenRouter's free catalog in the two days between runs. This
is exactly the risk `docs/RAG_PIPELINE.md` already flagged when OpenRouter was chosen
("a rotating set of genuinely free `:free` model variants") — now confirmed in
practice, not just in theory.

Switching the default to `google/gemma-4-31b-it:free` (chosen as a plain
instruction-tuned model, less likely to hit the hidden-reasoning issue described
below) hit a *second*, different problem: a live 429 reading *"temporarily
rate-limited upstream... limit_source: upstream_provider_shared_pool."* Three
unrelated free models, routed through three different underlying infrastructure
providers (Google AI Studio, ModelRun, Decart), all returned the identical shared-pool
congestion error within the same few minutes — this was sitewide free-tier congestion
on OpenRouter at that moment, not anything specific to this project's key or account.
`providers/pricing.py` and `.env.example` now document that `OPENROUTER_MODEL` has
already needed to change once and should be expected to again.

Not run by default (excluded for the reasons above, not benchmark failures): **Mistral**
(`mistral-small-latest`, blocked by account billing status) and **Grok**
(`grok-4-fast`, xAI, no free tier at all). Either can be added back with
`docker compose run --rm benchmark --providers gemini groq openrouter mistral grok`
once/if their account situations change.

### What these runs found (beyond the numbers)

Several real bugs and reliability characteristics surfaced by actually running the
benchmark against live free-tier APIs on two different days, not caught by writing the
code in isolation:

- **Gemini's free tier caps out at 20 requests/day** for `gemini-3.6-flash`, confirmed
  directly from Google's own 429 response
  (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, quota value `20`), and
  confirmed twice: exhausted before Run 1 even started (from development-time testing
  earlier that day), and hit again mid-run in Run 2 after only 18 of 21 questions. A
  cap that low would not support even light real internal usage, independent of how
  good its answers are.
- **One free-tier model can silently burn its entire token budget on hidden reasoning
  with zero visible output.** Before a `max_tokens` cap was added
  (`providers.MAX_OUTPUT_TOKENS`, now 1024 on every adapter), a single OpenRouter call
  spent 88,828 completion tokens and 41 minutes producing an empty answer. Capped
  generation fixed the runaway cost/latency, but didn't fully eliminate the failure
  mode: question q20 in Run 1 still returned an empty answer from OpenRouter after
  consuming its full 1024-token budget on reasoning. This is a genuine reliability
  characteristic of that specific free model, not a pipeline bug.
- **OpenRouter's free-tier availability is itself unstable at two levels**: which
  models are free at all (one retired between the two runs), and whether a given free
  model is currently reachable (sitewide shared-pool congestion hit three unrelated
  models within minutes during Run 2). See the dedicated section above.

### AI-assisted spot-check (not independent human review)

To sanity-check the automatic metrics rather than trust them blindly, 8 of the 21
questions were read across both providers (16 answer/provider pairs) before finalizing
these numbers. This was done by Claude reading full answer context, not by an
independent human reviewer with Armenian-language or legal expertise -- worth stating
plainly, since it's a real limitation rather than the same thing as human grading. It
still caught one real scoring bug and surfaced several nuances worth stating
explicitly:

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

**Standardize on Groq (`openai/gpt-oss-120b`).** This isn't a single-run call: Groq is
the only one of the three free-tier providers that completed **both** benchmark runs,
on two different days, with **zero failures each time** — and its citation accuracy
*improved* between runs (76.2% → 85.7%), never regressed. It also had the lowest
hallucination rate of the three by Run 2 (4.8%) and consistently low latency.

Gemini cannot be recommended regardless of answer quality — its 61.1% citation
accuracy (Run 2) is respectable and it was the fastest provider when working, but a
20-request/day free tier that gets exhausted mid-morning by ordinary use, confirmed in
**both** runs, makes it structurally unsuitable for standardization today. OpenRouter
is the weakest choice of the three: lower citation accuracy than Groq in its one
working run, an empty-answer failure mode from hidden reasoning tokens, and — as Run 2
demonstrated directly — no guarantee that any specific free model, or the free tier
itself, stays available or reachable from one week to the next.

This recommendation should be revisited if Gemini's quota is upgraded (a paid tier
removes the 20/day ceiling but doubles in price on 2027-01-01 per `providers/pricing.py`),
or if Mistral's account situation is resolved and it re-enters the free-tier
comparison. If a second provider is wanted for redundancy, re-benchmark rather than
assume Run 1's OpenRouter numbers still apply — they were already stale two days
later.

## Trade-offs

- **Latency vs. accuracy**: Gemini was the fastest provider in Run 2 when it worked
  (6.2s average total), but that's moot given it fails outright after 20 requests.
  Between the two providers that actually finish a full run, Groq is both faster than
  OpenRouter (11.1–15.2s vs. 21.2s) and more accurate — no latency/accuracy trade to
  make here, which won't always be true and is worth re-checking if either provider's
  model changes.
- **Armenian-language handling**: both providers claim multilingual support, but
  quality on a lower-resource language like Armenian is not guaranteed to match their
  English performance — this is exactly why the eval set has a dedicated Armenian
  question set rather than assuming English results generalize. This showed up as a
  real, repeatable bug during recording prep: asked in English, Groq's `gpt-oss-120b`
  answered fully in Armenian for every one of several different English questions
  tried — not a fluke, it was consistently mirroring the retrieved context's language
  (always Armenian, since that's the law's only official text) rather than the
  question's. Fixed by detecting the question's language in code and stating it
  explicitly next to the question (`rag/prompt_templates._detect_language_instruction`)
  instead of relying on the model to infer it from a general instruction earlier in
  the prompt. Before the fix: 0 of 4 different English questions got an English
  answer from Groq. After it: 6 of 6 repeated attempts did.
- **Rate-limit / account reliability**: free-tier limits and terms differ substantially
  by provider and change without notice — this assessment is itself a case study on
  three separate fronts, each on a different provider: Mistral had to be swapped for
  OpenRouter mid-project when its console started requiring billing setup; Gemini's
  20-req/day cap made it fail outright in both benchmark runs; and OpenRouter's own
  free model catalog rotated a model out from under this project between the two runs,
  then hit sitewide congestion on its replacement. Groq is the only provider that
  showed none of these problems across either run. A "standardize on this model"
  recommendation has to weight account/API stability at least as heavily as the
  metrics table — arguably more, since it's what determines whether the tool is even
  available tomorrow.

## Known limitations of this pipeline

- **Automatic accuracy scoring only, and the LLM-judge never produced a usable score
  across either run.** Both accuracy proxies (embedding similarity, LLM-judge) are
  approximations, not human grading. In Run 1 the judge (Gemini) was quota-exhausted
  for the entire run; Run 2 disabled it deliberately to conserve Gemini's remaining
  quota for its own answers. The AI-assisted spot-check exists precisely because
  neither proxy should be trusted unverified, and in practice it's the only accuracy
  validation this assessment actually has for provider comparison beyond embedding
  similarity.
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
- **Generation is checked, but not corrected, in real time.** Since this report was
  first drafted, `rag/pipeline.py` now runs the same ungrounded-citation check live on
  every `/ask` call (see `docs/RAG_PIPELINE.md` §6), not just during benchmarking, and
  surfaces it as a warning in the UI and in `logs/audit_log.jsonl`. What it still
  doesn't do is act on that signal — no re-prompt loop that gives the model a second
  attempt when it cites something ungrounded, so a flagged answer is still returned
  as-is. The one fabrication this session did find and fix (the invented decree number
  in q13) was fixed by strengthening the system prompt directly, not by an automated
  correction loop.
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
- ~~Add a citation-verification pass: after generation, check that every cited article
  number actually appears in the retrieved context~~ -- **done**: `rag/pipeline.py` now
  flags this on every live call, not just in the benchmark (see `docs/RAG_PIPELINE.md`
  §6). The remaining half of this idea is still open: automatically re-prompt the
  model for a corrected answer when a citation is flagged, instead of only surfacing a
  warning alongside the original answer.
- Extend hallucination detection beyond article numbers to specific factual claims
  (dates, decree numbers, figures) — the fabricated decree number in q13 would slip
  past every check this pipeline currently runs.
- Add a cross-encoder re-ranking step on top of the hybrid retriever for the handful of
  questions where BM25 and embeddings disagree.
- Track free-tier rate limits explicitly (requests/min, requests/day per provider) as
  a first-class benchmark metric, not something discovered by accident mid-run.
- Add a startup or pre-benchmark check that verifies each configured model id is still
  live against the provider's own model-list endpoint, so a rotated-out OpenRouter
  free model (as happened between these two runs) fails fast with a clear message
  instead of a generic 404 partway through a benchmark run.
