# RAG Pipeline — Design and Rationale

Source law: [Law of the Republic of Armenia on Electronic Communications](https://www.arlis.am/hy/acts/1869)
(arlis.am), a single HTML page, 13 chapters, 67 articles, ~125K characters, no PDF/OCR
step needed.

## 1. Document ingestion — `ingestion/scrape.py`, `ingestion/parse.py`

`scrape.py` fetches and saves the page verbatim to `data/raw/electronic_communications_law.html`,
so the pipeline is reproducible from a fixed snapshot rather than depending on the live
site being reachable at query time.

`parse.py` walks the HTML in document order and reconstructs the law's own structure:
- A chapter boundary is a centered paragraph matching `Գ Լ ՈՒ Խ N` (regex `CHAPTER_RE`).
- An article boundary is the two-cell `<table>` the source uses for every article
  heading — first cell `Հոդված N.`, second cell the article's title (regex `ARTICLE_RE`).
- Every plain `<p>` between two article boundaries is appended to the current
  article's body.

**Why parse by the document's own headings instead of, say, fixed-size windows or a
generic HTML-to-text conversion:** the law already defines its own atomic, citable
unit — the article. Parsing on that structure means every piece of text we ever
retrieve or generate from already knows exactly which article it belongs to, which is
a prerequisite for citation accuracy, not an afterthought bolted on later.

Output: `data/processed/articles.json`, one record per article:
`{article_num, article_title, chapter_num, chapter_title, text}`.

## 2. Chunking strategy — `ingestion/chunk.py`

Default: **one chunk per article.** Average article length here is ~1,870 characters —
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

## 3. Retrieval — `retrieval/embeddings.py`, `retrieval/vectorstore.py`,
`retrieval/bm25_index.py`, `retrieval/hybrid_retriever.py`

**Embeddings:** a local `sentence-transformers` multilingual model
(`intfloat/multilingual-e5-base`), not any of the three benchmarked LLM providers' own
embedding APIs.

*Why fix the embedder independently of the benchmarked LLMs:* the assessment's goal is
to compare Gemini vs. Groq vs. Mistral on an *identical* pipeline. If retrieval used
e.g. Gemini's embedding endpoint, any Gemini-specific embedding strength or weakness
would leak into the "which LLM answers best" comparison, confounding the benchmark. A
model-independent, local embedder isolates the comparison to the generation step,
which is the actual thing being evaluated. It's also free with no rate limit, which
matters when re-embedding the corpus during development.

**Vector store:** Chroma, embedded and file-persisted under `chroma_db/` — no separate
database process, matching the assessment's "minimal infra" framing.

**Keyword search:** BM25 (`rank_bm25`) over the same chunks. Armenian is morphologically
rich, and this text leans on exact defined terms and literal article-number references
("Հոդված 42") — cases where lexical overlap outperforms embedding similarity.

**Fusion:** reciprocal rank fusion (RRF) combines the vector and BM25 rankings into one
top-k list (`hybrid_retriever.py`), rather than picking one method or naively
concatenating results.

**Explicit article-number handling:** if the question itself names an article number
("Article 42" / "Հոդված 42" / "42-րդ հոդված"), that article's chunk is force-included
via a regex match, independent of the similarity/BM25 scores — a direct lookup like
that is exactly the case where an embedding model can plausibly misfire, and a literal
match is trivial to get right.

## 4. Context assembly — `rag/prompt_templates.py::assemble_context`

Retrieved chunks are de-duplicated, then re-sorted by **article number**, not
retrieval rank, before being inserted into the prompt. A multi-article synthesis
question (e.g. "what confidentiality duty and what penalty apply if...") reads far
more coherently to the model in law order than in similarity-score order.

Each chunk is tagged `[Հոդված N. Title]` so the citation format the model is asked to
produce maps directly onto retrieved content. Total assembled context is capped by a
character budget (`MAX_CONTEXT_CHARS`, ~12K chars) — a conservative, tokenizer-agnostic
proxy (~4 chars/token) chosen because the three providers use different tokenizers and
a single fixed token count wouldn't transfer cleanly across them.

## 5. Answer generation — `providers/`, `rag/pipeline.py`

`rag/prompt_templates.SYSTEM_PROMPT` is the single prompt every provider adapter
receives; the benchmark's premise (comparing providers on an identical pipeline) would
be undermined by any per-provider prompt tuning. The prompt instructs the model to:

1. answer only from the supplied context (no outside knowledge),
2. cite article numbers inline,
3. answer in the question's own language,
4. explicitly decline when the context doesn't support an answer, rather than guessing.

Rule 4 is what the adversarial eval questions test directly.

`providers/base.py::LLMProvider` defines one interface (`generate` → `ProviderResponse`
with text, prompt/completion tokens, time-to-first-token, total latency, and a
classified error type) that every adapter under `providers/` implements by streaming
the underlying SDK's chat/generate call — streaming is what makes TTFT measurable at
all, rather than only total latency. `providers/pricing.py` holds a static, dated,
sourced $/1M-token table so cost is reported at each provider's published paid rate
even though every call in this assessment runs on a free-tier key.

**On which providers are actually benchmarked:** `providers.FREE_TIER_PROVIDERS`
(currently Gemini, Groq, OpenRouter) is the set the default benchmark run and the
Streamlit Benchmark tab use — chosen because all three have a verified, ongoing,
no-card-required free tier. `providers.ALL_PROVIDERS` additionally includes Mistral and
Grok (xAI) — both fully implemented and selectable from the Ask tab, both currently
excluded from the default benchmark because neither can answer without a funded
account:

- **Mistral** was one of the original three until 2026-09-18, when testing with a real
  key found its console now gates every `chat.complete()` call behind enabling
  Pay-As-You-Go billing (`models.list()` works with no plan at all, but generation
  returns a flat 429 until PAYG is turned on) — a real, load-bearing finding from this
  assessment, not a hypothetical. **OpenRouter** replaced it: it hosts a rotating set of
  genuinely free `:free` model variants (verified live against its public,
  no-key-required `/models` endpoint), so `providers/openrouter_provider.py` calls
  `deepseek/deepseek-v4-flash-0731:free`.
- **Grok (xAI)** was added specifically because the assignment's example list names
  "Grok", easy to conflate with Groq (GroqCloud) — two unrelated companies. OpenAI was
  never added at all: as of this writing its API has no ongoing free tier either (a
  one-time trial credit, or an opt-in data-sharing program), the same problem as Grok
  and now Mistral.

`providers/PROVIDER_LABELS` spells out each provider's actual company (and, for Mistral
and Grok, the funding caveat) everywhere it's shown in the UI. Swapping Mistral for
OpenRouter here — one new adapter file, one registry entry, one constant updated — is
exactly the scenario the provider-agnostic interface in `base.py` exists for.

`rag/pipeline.py::answer_question` is the one function that calls
retrieve → assemble_context → generate — the live API (`api/main.py`), the Streamlit
Ask tab, and `eval/run_benchmark.py` all go through it, so there is exactly one code
path being benchmarked, not one per caller.

## What I'd change with more time

See the "What I would do differently" section of `docs/EVALUATION_REPORT.md` — kept
there rather than duplicated here since it's informed by the actual benchmark results.
