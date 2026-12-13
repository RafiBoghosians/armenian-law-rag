"""xAI's Grok -- not to be confused with Groq (GroqCloud), a different
company entirely; see providers/groq_provider.py. xAI exposes an
OpenAI-compatible chat completions API, so this adapter reuses the
`openai` SDK pointed at xAI's base URL rather than a bespoke client.
"""
import os
import time

from openai import OpenAI

from providers.base import MAX_OUTPUT_TOKENS, TEMPERATURE, LLMProvider

XAI_BASE_URL = "https://api.x.ai/v1"


class GrokProvider(LLMProvider):
    name = "grok"

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("XAI_MODEL", "grok-4-fast")
        self._client = OpenAI(api_key=os.environ["XAI_API_KEY"], base_url=XAI_BASE_URL, timeout=45.0)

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
            stream_options={"include_usage": True},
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
