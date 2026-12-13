# RAG Pipeline: Design and Rationale

Source law: [Law of the Republic of Armenia on Electronic Communications](https://www.arlis.am/hy/acts/1869)
(arlis.am), a single HTML page, 13 chapters, 67 articles, ~125K characters, no PDF/OCR
step needed.

## 1. Document ingestion (`ingestion/scrape.py`, `ingestion/parse.py`)

`scrape.py` fetches and saves the page verbatim to `data/raw/electronic_communications_law.html`,
so the pipeline is reproducible from a fixed snapshot rather than depending on the live
site being reachable at query time.

`parse.py` walks the HTML in document order and reconstructs the law's own structure:
- A chapter boundary is a centered paragraph matching `Գ Լ ՈՒ Խ N` (regex `CHAPTER_RE`).
- An article boundary is the two-cell `<table>` the source uses for every article
  heading: first cell `Հոդված N.`, second cell the article's title (regex `ARTICLE_RE`).
- Every plain `<p>` between two article boundaries is appended to the current
  article's body.

**Why parse by the document's own headings instead of, say, fixed-size windows or a
generic HTML-to-text conversion:** the law already defines its own atomic, citable
unit: the article. Parsing on that structure means every piece of text we ever
retrieve or generate from already knows exactly which article it belongs to, which is
a prerequisite for citation accuracy, not an afterthought bolted on later.

Output: `data/processed/articles.json`, one record per article:
`{article_num, article_title, chapter_num, chapter_title, text}`.

## 2. Chunking strategy (`ingestion/chunk.py`)

Default: **one chunk per article.** Average article length here is ~1,870 characters,
comfortably within any embedding model's or LLM's limits, so there is no need to split
further, and no reason to invent an overlap window (a technique that exists to avoid
severing context mid-topic, which doesn't apply when the chunk boundary is a real legal
boundary).

Exception: articles longer than `MAX_CHUNK_CHARS` (2,500 chars) are split into
paragraph-aligned sub-chunks (`_split_paragraphs`), each still carrying the same
`article_num`/`article_title` metadata. The split only ever happens on a paragraph
boundary and never crosses into a different article, so a citation is never ambiguous
about which article it came from.

**Why not semantic chunking (e.g. embedding-similarity-based splits) or fixed
token windows:** both are workarounds for not knowing a document's structure ahead of
time. Here we do know it, and it's more reliable than anything inferred after the fact.

## 3. Retrieval (`retrieval/embeddings.py`, `retrieval/vectorstore.py`,
`retrieval/bm25_index.py`, `retrieval/hybrid_retriever.py`)

**Embeddings:** a local `sentence-transformers` multilingual model
(`intfloat/multilingual-e5-base`), not any benchmarked LLM provider's own embedding
API.

*Why fix the embedder independently of the benchmarked LLMs:* the assessment's goal is
to compare Gemini vs. Groq vs. OpenRouter (see §5 for why this trio, not Mistral) on an
*identical* pipeline. If retrieval used e.g. Gemini's embedding endpoint, any
Gemini-specific embedding strength or weakness would leak into the "which LLM answers
best" comparison, confounding the benchmark. A model-independent, local embedder
isolates the comparison to the generation step, which is the actual thing being
evaluated. It's also free with no rate limit, which matters when re-embedding the
corpus during development.

**Vector store:** Chroma, embedded and file-persisted under `chroma_db/`. No separate
database process, matching the assessment's "minimal infra" framing.

*A detail worth being precise about:* the collection is created with
`metadata={"hnsw:space": "cosine"}`, but inspecting the collection's actual stored
configuration directly (`chroma_db/chroma.sqlite3` → `collections` table) shows the
real HNSW index space is `l2`, not `cosine`. That metadata key doesn't propagate to
the internal index config in `chromadb==0.5.23`, and the documented fix (a
`configuration=` object instead of `metadata=`) errors out under `PersistentClient` in
this version. This doesn't affect results: `embed_documents`/`embed_query` L2-normalize
every vector, and for unit-length vectors, ranking by L2 distance and by cosine
similarity are mathematically identical (`L2² = 2 − 2·cosine` for unit vectors). Search
quality is unaffected; only the index's self-reported label is misleading, which is
exactly the kind of thing worth verifying rather than assuming once you've set a
`metadata` key that sounds like it did what you asked.

**Keyword search:** BM25 (`rank_bm25`) over the same chunks. Armenian is morphologically
rich, and this text leans on exact defined terms and literal article-number references
("Հոդված 42"), cases where lexical overlap outperforms embedding similarity.

**Fusion:** reciprocal rank fusion (RRF) combines the vector and BM25 rankings into one
top-k list (`hybrid_retriever.py`), rather than picking one method or naively
concatenating results.

**Explicit article-number handling:** if the question itself names an article number
("Article 42" / "Հոդված 42" / "42-րդ հոդված"), that article's chunk is force-included
via a regex match, independent of the similarity/BM25 scores. A direct lookup like
that is exactly the case where an embedding model can plausibly misfire, and a literal
match is trivial to get right.

## 4. Context assembly (`rag/prompt_templates.py::assemble_context`)

Retrieved chunks are de-duplicated, then re-sorted by **article number**, not
retrieval rank, before being inserted into the prompt. A multi-article synthesis
question (e.g. "what confidentiality duty and what penalty apply if...") reads far
more coherently to the model in law order than in similarity-score order.

Each chunk is tagged `[Հոդված N. Title]` so the citation format the model is asked to
produce maps directly onto retrieved content. Total assembled context is capped by a
character budget (`MAX_CONTEXT_CHARS`, ~12K chars), a conservative, tokenizer-agnostic
proxy (~4 chars/token) chosen because the three providers use different tokenizers and
a single fixed token count wouldn't transfer cleanly across them.

## 5. Answer generation (`providers/`, `rag/pipeline.py`)

`rag/prompt_templates.SYSTEM_PROMPT` is the single prompt every provider adapter
receives; the benchmark's premise (comparing providers on an identical pipeline) would
be undermined by any per-provider prompt tuning. The prompt instructs the model to:

1. answer only from the supplied context (no outside knowledge),
2. cite article numbers inline,
3. answer in the question's own language,
4. explicitly decline when the context doesn't support an answer, rather than guessing,
5. never state a specific number/date/reference ID unless it's verbatim in the context,
6. treat a greeting or small talk as exactly that, not a question rule 4 should decline,
7. a real, well-formed excerpt on a different topic than the question is still a decline
   under rule 4, not an answer.

Rule 4 is what the adversarial eval questions test directly. Rule 5 was added after the
spot-check found a fabricated decree number (see `docs/EVALUATION_REPORT.md`). Rule 6 was
added after live testing showed Groq's `gpt-oss-120b` declining a plain "hello" under rule
4, since there was no context relevant to a greeting, while Gemini answered it naturally
without being told to. Rather than rely on one provider's own judgment to override a
literal reading of rule 4, the exception is now stated directly in the prompt so every
provider handles it the same way.

Rule 7 was added after a repeatable failure found while re-testing eval question q21 (a
social-media hate-speech question the law doesn't cover): retrieval always returns its 5
closest matches even when none are genuinely relevant, and for this question one of them,
Article 23 (how the regulator determines market dominance), is a real, complete, coherent
procedure, just not one that answers the question. Across 20 repeated live calls (Groq),
roughly half the time the model correctly declined, and roughly half the time it
confidently explained Article 23 as though it were the answer, a real, well-cited,
completely wrong response with no acknowledgment it wasn't addressing the actual question.
Rule 7 alone didn't fully fix this (still failed about half the time even with a concrete
worked example added to the prompt), and neither did lowering `TEMPERATURE` below. What
did resolve the live demo risk was realizing this failure was narrow to q21's specific
retrieval result, not a general problem: the eval set's other three adversarial questions
(GDPR, 5G spectrum, cybersecurity incident reporting) were 100% reliable across repeated
testing under the same setup. the live demo now uses the GDPR
question instead of q21 for this reason. Rule 7 and the temperature change were kept
regardless, since they're genuine improvements even though neither fully solved q21 on its
own; see `docs/EVALUATION_REPORT.md` for how this shows up in the Run 3 numbers.

Rule 3 alone turned out not to be reliable enough on its own: testing found Groq's
`gpt-oss-120b` answering entirely in Armenian for English questions, consistently,
across every different English question tried. This was almost certainly mirroring the
retrieved context's language (always Armenian, since that's the law's only official
text) rather than the question's. `rag/prompt_templates.build_user_prompt` now detects
the question's language in code and states the required answer language explicitly,
right next to the question, rather than leaving that inference to a general rule
stated earlier in the prompt. Confirmed reliable across repeated tests after the
change, where it had failed on every attempt before it.

`providers/base.py::LLMProvider` defines one interface (`generate` → `ProviderResponse`
with text, prompt/completion tokens, time-to-first-token, total latency, and a
classified error type) that every adapter under `providers/` implements by streaming
the underlying SDK's chat/generate call. Streaming is what makes TTFT measurable at
all, rather than only total latency. `providers/pricing.py` holds a static, dated,
sourced $/1M-token table so cost is reported at each provider's published paid rate
even though every call in this assessment runs on a free-tier key.

Every adapter also now passes `TEMPERATURE = 0.1` (`providers/base.py`), applied
uniformly so the benchmark's identical-pipeline comparison isn't biased toward whichever
provider happened to have a lower default. None of the five had a temperature set before;
each was running at its own provider's default, generally tuned for varied, natural-
sounding output, not the repeatable behavior a legal assistant answering from fixed
retrieved text should have. Not zero, since some models loop or degrade at temperature 0.

`ProviderResponse.ok` also now treats a stream that completes without raising but
produces no visible text as a failure (`error_type = "empty_response"`), not a successful
empty answer. This was already a known risk, it's the exact scenario `MAX_OUTPUT_TOKENS`
below exists for, but was still possible even with that cap in place, and a live Run 3
benchmark call confirmed it: Gemini returned a `completion_tokens: 0` empty response that
the benchmark's own summary logged as `"OK"` before this fix. See
`docs/EVALUATION_REPORT.md` for how that changed the reported numbers.

`generate()` also retries automatically (`tenacity`, up to 2 retries with exponential
backoff), but only for errors classified as `rate_limit` or `timeout`. An `auth_error`
or `malformed_output` won't fix itself on a second attempt, so those still fail
immediately rather than burning several seconds of backoff first. This makes the
benchmark's failure-rate metric mean "failed after a reasonable retry policy," not
"failed on the first transient hiccup," which is closer to how a real deployment would
behave.

**On which providers are actually benchmarked:** `providers.FREE_TIER_PROVIDERS`
(currently Gemini, Groq, OpenRouter) is the set the default benchmark run and the
Streamlit Benchmark tab use, chosen because all three have a verified, ongoing,
no-card-required free tier. `providers.ALL_PROVIDERS` additionally includes Mistral and
Grok (xAI), both fully implemented and selectable from the Ask tab, both currently
excluded from the default benchmark because neither can answer without a funded
account:

- **Mistral** was one of the original three until 2026-09-18, when testing with a real
  key found its console now gates every `chat.complete()` call behind enabling
  Pay-As-You-Go billing (`models.list()` works with no plan at all, but generation
  returns a flat 429 until PAYG is turned on), a real, load-bearing finding from this
  assessment, not a hypothetical. **OpenRouter** replaced it: it hosts a rotating set of
  genuinely free `:free` model variants (verified live against its public,
  no-key-required `/models` endpoint), so `providers/openrouter_provider.py` calls
  whatever `OPENROUTER_MODEL` names (default `google/gemma-4-31b-it:free` as of
  2026-09-20). "Rotating" isn't theoretical: the original default,
  `deepseek/deepseek-v4-flash-0731:free`, was retired from OpenRouter's free catalog
  entirely two days after it was first chosen. See `docs/EVALUATION_REPORT.md`'s Run 2
  for what that looked like in practice, including a second free model hitting sitewide
  congestion right after the swap.
- **Grok (xAI)** was added specifically because the assignment's example list names
  "Grok", easy to conflate with Groq (GroqCloud), two unrelated companies. OpenAI was
  never added at all: as of this writing its API has no ongoing free tier either (a
  one-time trial credit, or an opt-in data-sharing program), the same problem as Grok
  and now Mistral.

`providers/PROVIDER_LABELS` spells out each provider's actual company (and, for Mistral
and Grok, the funding caveat) everywhere it's shown in the UI. Swapping Mistral for
OpenRouter here (one new adapter file, one registry entry, one constant updated) is
exactly the scenario the provider-agnostic interface in `base.py` exists for.

`rag/pipeline.py::answer_question` is the one function that calls
retrieve, assemble_context, then generate. The live API (`api/main.py`), the Streamlit
Ask tab, and `eval/run_benchmark.py` all go through it, so there is exactly one code
path being benchmarked, not one per caller.

## 6. Grounding feedback loop (`rag/citations.py::ungrounded_citations`)

`eval/metrics.py`'s hallucination check (does the answer cite an article that wasn't
retrieved) originally only ran during a benchmark, after the fact. A real
hallucination in live use would only ever be noticed if someone happened to read that
row later. `rag/pipeline.py::answer_question` now runs the identical check on every
live call, not just benchmark runs: it compares the articles the model actually cited
against the articles it was actually given, and surfaces the mismatch immediately:
`AnswerResult.ungrounded_citations`, threaded through to the `/ask` response, a visible
warning in the Streamlit Ask tab, and every entry in `logs/audit_log.jsonl`.

This is a genuine, if basic, feedback loop rather than a one-time observation: every
ungrounded citation the system has ever produced is queryable in the audit log
(`grep`-able, one line per call), which is what turns "we noticed a hallucination once
during testing" into "we can see every time this has happened, in production, without
having to re-run a benchmark to find out." It's deliberately scoped as detection, not
correction. It doesn't re-prompt the model to fix itself (that would roughly double
API calls and, given this project's free-tier rate limits, was judged not worth the
cost for a first version); a real hallucination found this way was also used to
directly strengthen `rag/prompt_templates.SYSTEM_PROMPT` (rule 5, added after the
spot-check found a model inventing a specific decree number and date that weren't in
its context), turning one observed failure into a standing instruction against the
whole class of mistake, not just a note in a report.

## 7. Human feedback (`api/feedback_log.py`, Ask tab thumbs up/down)

Section 6 is an automated check, not a human judgment. Nothing in it involves an actual
person deciding anything, so it shouldn't be described as human-in-the-loop on its own.
The Ask tab has a real one: a thumbs up / thumbs down control under every answer. A
click posts to `POST /feedback` with the question, answer, provider, model, and vote,
which `api/feedback_log.py` appends to its own append-only log,
`logs/feedback.jsonl`, kept separate from the audit log so an automated flag is never
confused with an actual human opinion. Each `/ask` response carries a `request_id`
(generated in `api/main.py`, also written to the matching audit log row), which the
feedback row echoes back, so a vote can always be traced to the exact call and context
it was judging.

This is deliberately just a signal, not a training or auto-correction mechanism: there
is no fine-tuning loop and no automatic prompt change triggered by a downvote. What it
gives is the actual missing piece from Section 6, a real record of what a human thought
of a specific answer, queryable the same way the audit log is (`grep '"vote": "down"'
logs/feedback.jsonl`). Turning that into an automated retraining or prompt-update
pipeline would be a reasonable next step, not something this version claims to do.

## 8. Audit logging (`api/audit_log.py`)

Every `/ask` call appends one line to `logs/audit_log.jsonl`: timestamp, the question,
which provider/model answered, which articles were retrieved vs. actually cited, the
full answer text, and its token/latency/cost/error data.

**Why this exists, and why it's not just a debug log:** this tool is for a regulatory
affairs and legal team. If a decision or a customer dispute ever turns on "what did our
internal assistant say the law required, and what text was it looking at when it said
that," the audit trail is the first artifact compliance or legal will ask for. Not a
nice-to-have, the actual point of logging at all in this domain. It's deliberately a
plain append-only JSONL file rather than a database: durable, `grep`-able without
tooling, and the write path (`audit_log.record`) doesn't change if it's later pointed at
a real log pipeline (SIEM, object storage with retention rules, etc.) instead of a local
file. It intentionally only captures real `/ask` traffic, not `eval/run_benchmark.py`
runs. The audit trail's purpose is recording production usage, not internal evaluation
traffic, and conflating the two would make the log noisy for exactly the review it's
meant to support.

**What it deliberately does not do**, worth stating rather than assuming: no redaction,
retention policy, or access control on the log file itself. A real deployment would
need a retention/redaction policy before going live (see §8), since a user's question
text is logged verbatim and could contain incidental personal information even though
the law text itself contains none.

## 9. Security and compliance considerations

- **Prompt injection surface is narrower than a general-purpose RAG system.** The only
  document ever retrieved from is one fixed, versioned government legal text ingested
  once via `ingestion/scrape.py`, not arbitrary user-uploaded documents. That removes
  the most common RAG injection vector (a malicious document chunk instructing the
  model to ignore its system prompt) almost entirely, since the corpus isn't
  user-controlled. It isn't zero: if the ingestion source were ever changed to accept
  user-supplied documents, the context-assembly step would need explicit
  instruction-injection filtering before that content reached the model, which nothing
  here currently does.
- **No PII in the corpus.** The law's text is public government content; nothing
  retrieved or placed in a prompt originates from a customer record or private data
  source. The one place personal information could enter the system at all is a user
  typing it into their own question, which is why the audit log's retention/redaction
  policy (§7) matters for a real deployment even though the underlying legal content is
  fully public.
- **Third-party data exposure.** Every question and every retrieved excerpt of the law
  is sent to an external LLM API (Google, Groq, or OpenRouter's upstream model host) to
  generate an answer. For a bank, that means accepting each provider's data-handling
  terms for whatever leaves the perimeter in a prompt. Worth a real data processing
  agreement review before any production use, not just a demo-time assumption. Nothing
  in this assessment's scope addresses that; it's flagged here so it isn't silently
  assumed away.
- **Answers are grounded-only by construction, not just by prompt request.** The system
  prompt instructs the model not to use outside knowledge, but the real backstop is
  architectural: `rag/prompt_templates.assemble_context` is the *only* source of
  factual content in the prompt, so even a model that ignored the instruction has
  nothing outside the retrieved articles to draw on for law-specific claims. This is
  weaker than a hard technical guarantee (nothing stops a model from inventing a
  plausible-sounding but false statement), which is exactly what the eval report's
  hallucination-rate metric exists to measure empirically rather than assume away.

## What I'd change with more time

See the "What I would do differently" section of `docs/EVALUATION_REPORT.md`. Kept
there rather than duplicated here since it's informed by the actual benchmark results.
