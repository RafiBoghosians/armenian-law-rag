import os
import time

from mistralai import Mistral

from providers.base import MAX_OUTPUT_TOKENS, TEMPERATURE, LLMProvider


class MistralProvider(LLMProvider):
    name = "mistral"

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("MISTRAL_MODEL", "mistral-small-latest")
        self._client = Mistral(api_key=os.environ["MISTRAL_API_KEY"], timeout_ms=45000)

    def _call(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int, float | None]:
        start = time.monotonic()
        ttft = None
        text_parts: list[str] = []
        prompt_tokens = completion_tokens = 0

        stream = self._client.chat.stream(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=MAX_OUTPUT_TOKENS,
            temperature=TEMPERATURE,
        )
        for event in stream:
            data = getattr(event, "data", event)
            choices = getattr(data, "choices", None)
            if choices and choices[0].delta.content:
                if ttft is None:
                    ttft = time.monotonic() - start
                text_parts.append(choices[0].delta.content)
            usage = getattr(data, "usage", None)
            if usage:
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0

        return "".join(text_parts), prompt_tokens, completion_tokens, ttft
