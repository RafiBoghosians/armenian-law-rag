import os
import time

from google import genai
from google.genai import types

from providers.base import MAX_OUTPUT_TOKENS, TEMPERATURE, LLMProvider


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
        self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options={"timeout": 45.0})

    def _call(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int, float | None]:
        start = time.monotonic()
        ttft = None
        text_parts: list[str] = []
        usage = None

        stream = self._client.models.generate_content_stream(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                temperature=TEMPERATURE,
            ),
        )
        for chunk in stream:
            if getattr(chunk, "text", None):
                if ttft is None:
                    ttft = time.monotonic() - start
                text_parts.append(chunk.text)
            if getattr(chunk, "usage_metadata", None):
                usage = chunk.usage_metadata

        prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
        completion_tokens = getattr(usage, "candidates_token_count", 0) or 0
        return "".join(text_parts), prompt_tokens, completion_tokens, ttft
