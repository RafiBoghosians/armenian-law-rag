"""Static published pricing, used to report cost even though every call in
this project runs on a free tier.

Rates are USD per 1M tokens, captured manually from each provider's public
pricing page on 2026-09-18. Provider pricing changes without notice --
re-check the source pages before quoting these numbers outside this
assessment. Recorded here (not fetched live) so every benchmark run is
reproducible from a fixed, documented snapshot.

Sources:
  Gemini:  https://ai.google.dev/gemini-api/docs/pricing -- gemini-2.5-flash
           has been retired for new users in favor of gemini-3.6-flash (the
           model id this project now defaults to, see GEMINI_MODEL). Its
           listed rate is introductory pricing in effect through
           2026-12-31 ($0.75 in / $3.75 out); it rises to $1.50 / $7.50 on
           2027-01-01 -- worth noting in the evaluation report since a
           "standardize on this model" recommendation should account for
           the price roughly doubling shortly after this assessment.
  Groq:    https://console.groq.com/docs/model/openai/gpt-oss-120b -- Groq
           retired llama-3.3-70b-versatile; this project now defaults to
           openai/gpt-oss-120b (see GROQ_MODEL)
  Mistral: https://mistral.ai/pricing (kept for reference -- Mistral's
           console now gates all inference behind enabling Pay-As-You-Go
           billing, confirmed 2026-09-18; see FREE_TIER_PROVIDERS in
           providers/__init__.py. Not part of the default benchmark run.)
  OpenRouter: https://openrouter.ai/api/v1/models (public, no key needed).
           This project's default free model has already rotated out once --
           deepseek/deepseek-v4-flash-0731:free (used through 2026-09-18) was
           retired from OpenRouter's free catalog by 2026-09-20 (confirmed via
           a live 404 asking callers to use the paid slug instead), replaced
           with google/gemma-4-31b-it:free. Expect this to keep happening;
           OpenRouter's free tier is explicitly a rotating set, not a fixed
           model. google/gemma-4-31b-it:free costs $0 to actually call; the
           rate below is its non-":free" sibling's published per-token price
           (prompt $0.00000009, completion $0.00000034), i.e. what this model
           would cost at OpenRouter's standard paid rate.
  xAI:     https://docs.x.ai/docs/models (grok-4-fast rate is an approximate
           figure pending re-verification -- xAI's pricing page/model
           lineup has changed frequently; confirm before citing this number
           anywhere outside this assessment. Also note: like Mistral above,
           xAI's API requires a funded/paid account rather than an ongoing
           no-cost free tier -- Gemini/Groq/OpenRouter are the only three
           confirmed to need neither.)
"""

# (provider, model) -> {"input": $/1M input tokens, "output": $/1M output tokens}
PRICING_USD_PER_1M: dict[tuple[str, str], dict[str, float]] = {
    ("gemini", "gemini-3.6-flash"): {"input": 0.75, "output": 3.75},
    ("groq", "openai/gpt-oss-120b"): {"input": 0.15, "output": 0.60},
    ("mistral", "mistral-small-latest"): {"input": 0.10, "output": 0.30},
    ("grok", "grok-4-fast"): {"input": 0.20, "output": 0.50},
    ("openrouter", "google/gemma-4-31b-it:free"): {"input": 0.09, "output": 0.34},
}


def estimate_cost_usd(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = PRICING_USD_PER_1M.get((provider, model))
    if rates is None:
        return 0.0
    return (prompt_tokens / 1_000_000) * rates["input"] + (completion_tokens / 1_000_000) * rates["output"]
