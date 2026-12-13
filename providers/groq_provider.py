import os
import time

from groq import Groq

from providers.base import MAX_OUTPUT_TOKENS, TEMPERATURE, LLMProvider


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
        self._client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=45.0)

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
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if ttft is None:
                    ttft = time.monotonic() - start
                text_parts.append(delta)
            usage = getattr(getattr(chunk, "x_groq", None), "usage", None)
            if usage:
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0

        return "".join(text_parts), prompt_tokens, completion_tokens, ttft
