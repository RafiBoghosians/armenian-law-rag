"""OpenRouter -- an aggregator that fronts many providers' models, including
a rotating set of genuinely free ":free" variants (no card on file, verified
against their public /models endpoint, which needs no API key at all). Added
as the third free-tier provider after Mistral's console started gating all
inference behind a Pay-As-You-Go billing setup (see docs/RAG_PIPELINE.md).

OpenRouter exposes an OpenAI-compatible chat completions API, so this reuses
the `openai` SDK the same way providers/grok_provider.py does.
"""
import os
import time

from openai import OpenAI

from providers.base import MAX_OUTPUT_TOKENS, TEMPERATURE, LLMProvider

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterProvider(LLMProvider):
    name = "openrouter"

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
        self._client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url=OPENROUTER_BASE_URL, timeout=45.0)

    def _call(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int, float | None]:
        start = time.monotonic()
        ttft = None
        text_parts: list[str] = []
        prompt_tokens = completion_tokens = 0

        stream = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            stream=True,
            max_tokens=MAX_OUTPUT_TOKENS,
            temperature=TEMPERATURE,
            extra_body={"usage": {"include": True}},  # OpenRouter's streaming-usage opt-in
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if ttft is None:
                    ttft = time.monotonic() - start
                text_parts.append(delta)
            if getattr(chunk, "usage", None):
                prompt_tokens = getattr(chunk.usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(chunk.usage, "completion_tokens", 0) or 0

        return "".join(text_parts), prompt_tokens, completion_tokens, ttft
