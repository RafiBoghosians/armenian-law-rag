"""Static published pricing, used to report cost even though every call in
this project runs on a free tier.

Rates are USD per 1M tokens, captured manually from each provider's public
pricing page on 2026-09-17. Provider pricing changes without notice --
re-check the source pages before quoting these numbers outside this
assessment. Recorded here (not fetched live) so every benchmark run is
reproducible from a fixed, documented snapshot.

Sources:
  Gemini:  https://ai.google.dev/gemini-api/docs/pricing
  Groq:    https://groq.com/pricing
  Mistral: https://mistral.ai/pricing
"""

# (provider, model) -> {"input": $/1M input tokens, "output": $/1M output tokens}
PRICING_USD_PER_1M: dict[tuple[str, str], dict[str, float]] = {
    ("gemini", "gemini-2.5-flash"): {"input": 0.30, "output": 2.50},
    ("groq", "llama-3.3-70b-versatile"): {"input": 0.59, "output": 0.79},
    ("mistral", "mistral-small-latest"): {"input": 0.10, "output": 0.30},
}


def estimate_cost_usd(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = PRICING_USD_PER_1M.get((provider, model))
    if rates is None:
        return 0.0
    return (prompt_tokens / 1_000_000) * rates["input"] + (completion_tokens / 1_000_000) * rates["output"]
