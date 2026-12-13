# Evaluation Report

## Method

`eval/dataset.json` holds 21 ground-truth questions against the Law on Electronic
Communications: 11 answerable in Armenian, 10 in English, 6 adversarial (4 asking
about a topic the law doesn't cover, such as GDPR-style data protection, 5G spectrum,
cybersecurity incident reporting, or social-media content moderation, and 2 requiring
synthesis across multiple articles), comfortably above the assignment's minimums
(≥15 total, ≥5 AM, ≥5 EN, ≥3 adversarial).

`eval/run_benchmark.py` sends every question through the identical pipeline
(`rag/pipeline.answer_question`) once per provider and scores each answer with
`eval/metrics.py`. The default benchmark run covers `providers.FREE_TIER_PROVIDERS`:
**Gemini** (Google), **Groq** (GroqCloud), and **OpenRouter** (a free-model
aggregator), the three verified to have a genuine, ongoing, no-card-required free
tier. Two more providers are fully wired up and selectable from the Ask tab but
excluded from the default benchmark, each for a documented reason (full story in
`docs/RAG_PIPELINE.md` §5):

- **Mistral** was one of the original three until testing with a real key found its
  console now requires enabling Pay-As-You-Go billing before any `chat.complete()`
  call succeeds. A genuine finding from this assessment, not a guess. **OpenRouter
  replaced it** as the third free-tier provider.
- **Grok (xAI)** was added to cover the assignment's example list literally (it names
  "Grok", not "Groq", two unrelated companies), but xAI's API has never had a no-card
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
| Failure rate | Share of calls that errored after retries, classified as rate_limit / timeout / malformed_output / empty_response / other |

## Benchmark results

This assessment ran the full benchmark **three times across four days**, and the runs
turned out to be as informative about provider *reliability* as about answer quality,
which is itself the point of testing against live free-tier APIs instead of assuming
they behave like a stable, versioned product.

### Run 1: 2026-09-18 ([raw](../eval/results/raw_20260918T225523Z.json) /
[summary](../eval/results/summary_20260918T225523Z.json))

| Provider | Model | Citation acc. | Hallucination rate | Embedding sim. | LLM-judge | Avg TTFT (s) | Avg total (s) | Avg tokens (prompt/completion) | Total cost (est., 21 q) | Failure rate |
|---|---|---|---|---|---|---|---|---|---|---|
| **Groq** | openai/gpt-oss-120b | 76.2% | 9.5% | 0.887 | n/a | 10.7 | 11.1 | 2258 / 396 | $0.0121 | **0%** |
| OpenRouter | deepseek-v4-flash-0731:free | 52.4% | 9.5% | 0.883 | n/a | 6.7 | 21.2 | 3914 / 731 | $0.0068 | 0% |
| Gemini | gemini-3.6-flash | n/a | n/a | n/a | n/a | n/a | n/a | n/a | $0.00 | **100%** |

LLM-judge is `n/a`: the judge (Gemini) hit its own free-tier quota for the entire run,
so every judge call failed. An actual outcome of this run, not a design choice.

### Run 2: 2026-09-20, two days later ([raw](../eval/results/raw_20260920T101138Z.json) /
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
(76.2% to 85.7%). **Gemini** got real quality data for the first time this run: 61.1%
citation accuracy, sitting between Groq and OpenRouter, and genuinely the fastest of
the three (6.2s average) when it isn't rate-limited, but still hit its daily cap again
partway through a single 21-question run, confirming Run 1's finding wasn't a
one-off. **OpenRouter failed for a new reason entirely**: see below.

### OpenRouter's free catalog is a moving target, confirmed twice in two days

Attempting Run 2, every OpenRouter call for `deepseek/deepseek-v4-flash-0731:free`
returned a 404: *"This model is unavailable for free. The paid version is available
now, use this slug instead: deepseek/deepseek-v4-flash-0731."* The model used in Run
1 had been retired from OpenRouter's free catalog in the two days between runs. This
is exactly the risk `docs/RAG_PIPELINE.md` already flagged when OpenRouter was chosen
("a rotating set of genuinely free `:free` model variants"), now confirmed in
practice, not just in theory.

Switching the default to `google/gemma-4-31b-it:free` (chosen as a plain
instruction-tuned model, less likely to hit the hidden-reasoning issue described
below) hit a *second*, different problem: a live 429 reading *"temporarily
rate-limited upstream... limit_source: upstream_provider_shared_pool."* Three
unrelated free models, routed through three different underlying infrastructure
providers (Google AI Studio, ModelRun, Decart), all returned the identical shared-pool
congestion error within the same few minutes. This was sitewide free-tier congestion
on OpenRouter at that moment, not anything specific to this project's key or account.
`providers/pricing.py` and `.env.example` now document that `OPENROUTER_MODEL` has
already needed to change once and should be expected to again.

Not run by default (excluded for the reasons above, not benchmark failures): **Mistral**
(`mistral-small-latest`, blocked by account billing status) and **Grok**
(`grok-4-fast`, xAI, no free tier at all). Either can be added back with
`docker compose run --rm benchmark --providers gemini groq openrouter mistral grok`
once/if their account situations change.

### Run 3: 2026-09-22 ([raw](../eval/results/raw_20260922T070111Z.json) /
[summary](../eval/results/summary_20260922T070111Z.json))

This run happened after two pipeline changes, both made because of a reliability problem
found while re-testing the eval set (full story below): every provider now calls with
`TEMPERATURE = 0.1` instead of its own default, and the system prompt gained a seventh
rule addressing a specific hallucination pattern.

A first attempt at this run (`raw_20260922T063721Z.json`) hit a transient DNS resolution
failure inside the local Docker network partway through, unrelated to any provider. Five
of Gemini's eleven failures that attempt were this local network artifact, not a real
finding, so that attempt was discarded rather than reported here.

| Provider | Model | Citation acc. | Hallucination rate | Embedding sim. | Avg TTFT (s) | Avg total (s) | Avg tokens (prompt/completion) | Total cost (est., 21 q) | Failure rate |
|---|---|---|---|---|---|---|---|---|---|
| **Groq** | openai/gpt-oss-120b | **81.0%** | **0%** | 0.912 | 9.8 | 10.1 | 2579 / 336 | $0.0124 | **0%** |
| Gemini | gemini-3.6-flash | n/a | n/a | n/a | n/a | n/a | n/a | $0.00 | **100%** |
| OpenRouter | google/gemma-4-31b-it:free | n/a | n/a | n/a | n/a | n/a | n/a | $0.00 | **100%** |

**Groq's best run yet**: zero failures, a 0% hallucination rate (the first run to hit
exactly zero), and its highest citation accuracy across all three runs (76.2% to 85.7% to
81.0%, consistently strong, not a fluke of one good day).

**Gemini and OpenRouter both failed outright, for reasons already seen before, now
confirmed a third time.** Gemini's 20-request/day quota was exhausted before this run
even started, from earlier testing that same session, the same pattern as Run 1.
OpenRouter hit a different, newly-confirmed limit this time: not the per-account issue
from Run 1/2, but a sitewide `free-models-per-min` cap of 20 requests/minute across every
free model on the platform, confirmed directly in the 429 response headers
(`X-RateLimit-Limit: 20`). Running 21 questions against a free model in quick succession
is, on its own, enough to exhaust this limit almost immediately. There's no pacing or
backoff strategy that avoids it within a single fast benchmark run without deliberately
slowing the whole run down.

**A real failure-counting bug was caught live in this run's data, then fixed.** Gemini's
raw results include one row (q08) logged as `"OK"` with an empty answer:
`completion_tokens: 0`. `ProviderResponse.ok` (`providers/base.py`) considered a stream
that completes without raising but produces no visible text a success, as long as
`error_type` was still `None`, exactly the failure mode `MAX_OUTPUT_TOKENS` exists for,
still possible even with that cap in place. Fixed to classify this as
`error_type = "empty_response"`, a real failure, not a successful empty answer. The
Gemini row in the table above already reflects the correction (100% failure, not the raw
95.2% the unfixed code would have reported); the raw JSON file itself still shows the
original, uncorrected data, since fixing counting logic after the fact shouldn't mean
silently editing already-recorded results.

### Why this run happened: a repeatable hallucination found while re-testing q21

While re-verifying the eval set's adversarial questions for the recording, q21 (a
social-media hate-speech question this law doesn't cover) turned out to fail unpredictably
with Groq: correctly declining roughly half the time, and roughly half the time
confidently explaining Article 23, a real article about how the regulator determines
market dominance, as though it answered the question, with no acknowledgment it hadn't.
Both outcomes came from the identical retrieved context and question, run repeatedly.

The cause: retrieval always returns its 5 closest matches even when none are genuinely
relevant, and for this specific question, one of them is a complete, coherent, real
procedure. It just isn't the one asked about. Across 20 repeated live calls, three
different fixes were tried in order: a system-prompt rule stating the topic simply wasn't
covered, a stronger version naming a concrete example of the exact failure pattern, and
lowering `TEMPERATURE` to 0.1. None of the three, alone or combined, brought the failure
rate to zero, it stayed around 50% throughout.

What did resolve the practical risk was checking whether this was a general problem or
specific to this one question's retrieval result: it was the latter. The eval set's other
three adversarial questions (GDPR, 5G spectrum bands, cybersecurity incident reporting)
were 100% reliable across repeated testing under the identical setup. `q21` remains in the
eval dataset and gets scored honestly in every future run, including whatever it scores
next time this benchmark runs, but the live demo now uses the
GDPR question instead, since a live recording needs a demo that doesn't fail on a coin
flip. Both prompt changes (rule 7 and the temperature change) were kept in the pipeline
regardless, since they're genuine improvements even though neither fully solved q21 on
its own, an honest example of a fix that helps without being a complete fix.

### What these runs found (beyond the numbers)

Several real bugs and reliability characteristics surfaced by actually running the
benchmark against live free-tier APIs across three different days, not caught by writing
the code in isolation:

- **Gemini's free tier caps out at 20 requests/day** for `gemini-3.6-flash`, confirmed
  directly from Google's own 429 response
  (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, quota value `20`), and
  confirmed on all three runs: exhausted before Run 1 even started (from
  development-time testing earlier that day), hit mid-run in Run 2 after only 18 of 21
  questions, and exhausted before Run 3 started too. A cap that low would not support
  even light real internal usage, independent of how good its answers are.
- **OpenRouter's free tier has a sitewide per-minute cap on top of its other problems.**
  Run 3 hit a different limit than Run 2's model-retirement and congestion issues: a
  flat `free-models-per-min` rate of 20 requests/minute across every free model on the
  platform, confirmed directly in the 429 response's `X-RateLimit-Limit: 20` header.
  Running the 21-question eval set against any free OpenRouter model in normal sequence
  is, on its own, enough to exhaust this within the run. Three separate OpenRouter
  failure modes now confirmed across three runs: a retired model, sitewide shared-pool
  congestion, and this per-minute cap.
- **A stream that completes without error but returns no visible text was being counted
  as a successful answer.** `ProviderResponse.ok` (`providers/base.py`) only checked
  `error_type is None`, not whether any text actually came back. Caught live in Run 3:
  Gemini's one nominally-successful row (`q08`) had `completion_tokens: 0`, an empty
  answer logged as `"OK"`. Fixed to classify this as its own failure type,
  `error_type = "empty_response"`, rather than silently inflating a provider's apparent
  success rate with answers that said nothing.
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
independent human reviewer with Armenian-language or legal expertise, worth stating
plainly, since it's a real limitation rather than the same thing as human grading. It
still caught one real scoring bug and surfaced several nuances worth stating
explicitly:

- **Bug found and fixed**: the decline-detection regex only matched "**does** not
  cover/address/..." and a narrow set of Armenian negations. Real answers routinely
  used "**do** not contain," "cannot answer," and Armenian forms like "չկա" ("there
  isn't") and "նշում" ("mention") that the original pattern list missed entirely.
  6 of 8 sampled adversarial rows were false-positive "hallucinations" from this gap
  alone. Fixed in `eval/metrics.py` and reflected in the numbers above.
- **A genuine hallucination, correctly caught**: asked about cybersecurity incident
  reporting (a topic this law doesn't cover), Groq didn't decline. It relabeled real
  but unrelated provisions (network outage/fault reporting, Articles 47 and 54) as if
  they answered the cybersecurity question. Confident-sounding and well-cited, and
  still wrong. Exactly the failure mode this eval set's adversarial questions exist to
  catch.
- **A citation that was "right" without being grounded**: for the synthesis question
  about confidentiality and penalties (q16), OpenRouter cited all three expected
  articles (49, 51, 63) correctly, but one of them wasn't actually in the chunks our
  retriever supplied for that query. The model's answer was accurate, most likely from
  its own training data rather than the retrieved context, which the hallucination
  metric correctly flags as ungrounded even though the citation itself was correct.
  This is a real, subtle distinction: "cited the right article" and "grounded in what
  we actually retrieved" aren't the same claim, and a legal tool should care about the
  second one specifically.
- **A hallucination our metric doesn't catch**: OpenRouter's answer to "when does this
  law enter into force" (q13) added an unprompted, specific detail (a decree number
  and signing date) that wasn't present anywhere in the retrieved context. It happens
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
the only one of the three free-tier providers that completed **all three** benchmark
runs, across four days, with **zero failures every time**, and its citation accuracy has
stayed consistently strong across all three (76.2%, 85.7%, 81.0%), never dropping to a
weak result. Run 3 was also its first run with an exactly 0% hallucination rate.

Gemini cannot be recommended regardless of answer quality. Its 61.1% citation accuracy
(Run 2) is respectable and it was the fastest provider when working, but a 20-request/day
free tier that gets exhausted before a single full run can complete, confirmed in **all
three** runs, makes it structurally unsuitable for standardization today. OpenRouter is
the weakest choice of the three: lower citation accuracy than Groq in its one working run,
an empty-answer failure mode from hidden reasoning tokens, and, across Runs 2 and 3, three
separate and different reliability failures (a retired free model, sitewide shared-pool
congestion, and a flat 20-requests-per-minute sitewide cap), no guarantee that any
specific free model, or the free tier itself, stays usable from one run to the next.

This recommendation should be revisited if Gemini's quota is upgraded (a paid tier
removes the 20/day ceiling but doubles in price on 2027-01-01 per `providers/pricing.py`),
or if Mistral's account situation is resolved and it re-enters the free-tier
comparison. If a second provider is wanted for redundancy, re-benchmark rather than
assume any previous run's OpenRouter or Gemini numbers still apply. All three runs so far
have found each of them stale or failing outright by the time of the next run.

## Trade-offs

- **Latency vs. accuracy**: Gemini was the fastest provider in Run 2 when it worked
  (6.2s average total), but that's moot given it fails outright after 20 requests.
  Between the two providers that actually finish a full run, Groq is both faster than
  OpenRouter (11.1 to 15.2s vs. 21.2s) and more accurate. No latency/accuracy trade to
  make here, which won't always be true and is worth re-checking if either provider's
  model changes.
- **Armenian-language handling**: both providers claim multilingual support, but
  quality on a lower-resource language like Armenian is not guaranteed to match their
  English performance. This is exactly why the eval set has a dedicated Armenian
  question set rather than assuming English results generalize. This showed up as a
  real, repeatable bug during recording prep: asked in English, Groq's `gpt-oss-120b`
  answered fully in Armenian for every one of several different English questions
  tried. Not a fluke, it was consistently mirroring the retrieved context's language
  (always Armenian, since that's the law's only official text) rather than the
  question's. Fixed by detecting the question's language in code and stating it
  explicitly next to the question (`rag/prompt_templates._detect_language_instruction`)
  instead of relying on the model to infer it from a general instruction earlier in
  the prompt. Before the fix: 0 of 4 different English questions got an English
  answer from Groq. After it: 6 of 6 repeated attempts did.
- **Rate-limit / account reliability**: free-tier limits and terms differ substantially
  by provider and change without notice. This assessment is itself a case study on
  three separate fronts, each on a different provider: Mistral had to be swapped for
  OpenRouter mid-project when its console started requiring billing setup; Gemini's
  20-req/day cap made it fail outright in all three benchmark runs; and OpenRouter
  failed for three different reasons across Runs 2 and 3 alone (a retired free model,
  sitewide shared-pool congestion, and a flat 20-requests-per-minute sitewide cap).
  Groq is the only provider that showed none of these problems across any run. A
  "standardize on this model" recommendation has to weight account/API stability at
  least as heavily as the metrics table, arguably more, since it's what determines
  whether the tool is even available tomorrow.
- **Determinism vs. natural-sounding variation**: every provider now calls with
  `TEMPERATURE = 0.1` (`providers/base.py`), added after live testing found the same
  question, against the identical retrieved context, producing meaningfully different
  behavior from Groq call to call, in one case a coherent, confidently wrong answer
  roughly half the time. A legal assistant answering from fixed retrieved text should
  behave the same way on the same input; a near-zero temperature trades away the more
  varied, conversational phrasing a higher default would give for that consistency.
  Worth noting honestly: this change alone did not fully resolve the specific failure
  that prompted it (see Run 3's q21 writeup above), so it should be read as a real
  improvement to answer consistency generally, not a guaranteed fix for any one
  question.

## Known limitations of this pipeline

- **Automatic accuracy scoring only, and the LLM-judge never produced a usable score
  across any of the three runs.** Both accuracy proxies (embedding similarity,
  LLM-judge) are approximations, not human grading. In Run 1 the judge (Gemini) was
  quota-exhausted for the entire run; Run 2 disabled it deliberately to conserve
  Gemini's remaining quota for its own answers; Run 3 used the default judge again but
  Gemini's quota was already exhausted before the run started, so only 1 of Groq's 21
  answers actually got judged, not a usable sample. The AI-assisted spot-check exists
  precisely because neither proxy should be trusted unverified, and in practice it's
  the only accuracy validation this assessment actually has for provider comparison
  beyond embedding similarity.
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
  doesn't do is act on that signal: no re-prompt loop that gives the model a second
  attempt when it cites something ungrounded, so a flagged answer is still returned
  as-is. The one fabrication this session did find and fix (the invented decree number
  in q13) was fixed by strengthening the system prompt directly, not by an automated
  correction loop.
- **One document.** The pipeline is built and tuned against one law; chunking/retrieval
  choices that work well for this document's structure aren't validated against
  differently-formatted legal texts.
- **The article-heading parser loses or misattributes chapter titles for some
  chapters, and one article's stored text has a stray heading inside it.** Confirmed
  directly against `data/processed/articles.json`: chapters 1, 4, 5, 10, and 12 (5 of
  13) have an empty `chapter_title`, and Article 21's actual text field ends with a
  line that's really the next chapter's title. `ingestion/parse.py` only captures a
  chapter title when it shares a paragraph with the "ԳԼՈՒԽ N" marker; when the title
  sits on its own paragraph, as it does for these chapters, it's either dropped (if no
  article is open yet) or appended into whatever article happens to be open at the
  time. `chapter_title` isn't used in the prompt or embedding text, so the missing
  titles are metadata-only. The stray heading in Article 21's text is not
  metadata-only: it's part of what actually gets embedded, BM25-indexed, and sent to
  the model as that article's content. Found during a fresh code review, not fixed
  this session, since re-running ingestion this close to the recording risked shifting
  retrieval results for the already-verified demo questions.
- **The benchmark measures accuracy from one pass per question, not consistency
  across repeated calls.** Found by accident, not by the benchmark itself:
  hand-testing question q21 repeatedly showed Groq giving a correct decline about half
  the time and a confidently wrong answer the other half, on the identical retrieved
  context (see Run 3's writeup above). A single-pass benchmark run can't tell a
  consistently-right answer apart from a coin-flip one; both just show up as
  "correct" or "incorrect" depending on which run happened to execute.

## What I would do differently with more time

- Point the LLM-judge at Groq or OpenRouter instead of Gemini, since three separate
  runs across four days have shown Gemini's 20-request/day quota is too tight to
  reliably spend on judging in addition to answering its own 21 questions.
- Split `citation_correct` into "cited to support an answer" vs. "cited while
  declining/explaining absence" so a transparent decline isn't scored the same as a
  fabricated citation, per the spot-check finding above.
- ~~Add a citation-verification pass: after generation, check that every cited article
  number actually appears in the retrieved context~~. **Done**: `rag/pipeline.py` now
  flags this on every live call, not just in the benchmark (see `docs/RAG_PIPELINE.md`
  §6). The remaining half of this idea is still open: automatically re-prompt the
  model for a corrected answer when a citation is flagged, instead of only surfacing a
  warning alongside the original answer.
- Extend hallucination detection beyond article numbers to specific factual claims
  (dates, decree numbers, figures). The fabricated decree number in q13 would slip
  past every check this pipeline currently runs.
- Add a cross-encoder re-ranking step on top of the hybrid retriever for the handful of
  questions where BM25 and embeddings disagree.
- Track free-tier rate limits explicitly (requests/min, requests/day per provider) as
  a first-class benchmark metric, not something discovered by accident mid-run.
- Add a startup or pre-benchmark check that verifies each configured model id is still
  live against the provider's own model-list endpoint, so a rotated-out OpenRouter
  free model (as happened between Runs 1 and 2) fails fast with a clear message
  instead of a generic 404 partway through a benchmark run.
- Add a code-level relevance check before generation, rather than relying only on
  prompt engineering, for cases like q21 where retrieval returns a real but unrelated
  article. Three rounds of prompt and temperature changes only got that specific
  question's failure rate down to roughly 50%, not zero. A lightweight second pass
  (even a cheap classification call asking "does any excerpt actually address this
  question") is a more robust fix than continuing to tune prompt wording against one
  failing case, and would generalize to other questions with a similar retrieval
  shape, not just this one.
- Fix `ingestion/parse.py`'s chapter-heading capture so a title on its own paragraph
  is correctly attached, instead of being dropped or bleeding into whichever article
  happens to be open at the time. This is a real, currently-unfixed bug, not a
  hypothetical one, see Known limitations above.
- Actually close the human-feedback loop. `api/feedback_log.py` and the Ask tab's
  thumbs up/down buttons capture a real per-question judgment (`logs/feedback.jsonl`),
  but nothing reads that log today. A useful next step would be a periodic review of
  downvoted answers to find new prompt gaps, or building a curated regression set from
  them, rather than letting the log sit unused.
- Track answer-to-answer consistency as an explicit benchmark metric, not just
  single-pass accuracy. Run each question multiple times per provider and report a
  variance or agreement rate alongside citation accuracy, since the q21 instability
  was only found by accident, through manual repeated testing outside the formal
  benchmark, not by the benchmark itself.
