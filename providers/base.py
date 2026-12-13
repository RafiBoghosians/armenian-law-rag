"""Provider-agnostic interface every LLM adapter implements.

The benchmark and the live /ask endpoint both talk only to this
interface, never to a specific SDK -- that's what made adding Grok and
OpenRouter after the fact (and swapping Mistral out of the default
benchmark) a one-file-plus-registry-entry change each time, not a
rewrite. generate() also owns retrying transient failures (rate limits,
timeouts) so every adapter gets that behavior for free rather than
reimplementing it per SDK.
"""
import dataclasses
import time
from abc import ABC, abstractmethod

import tenacity

# Applied by every adapter's API call. Without this, a model that spends
# excessive hidden "reasoning" tokens before any visible output (observed
# live: one free-tier model burned 88K completion tokens and 41 minutes on
# a single question, producing an empty answer) has nothing bounding it --
# a streaming connection that keeps sending bytes never trips a plain
# request timeout, since it's not idle. 1024 tokens is generous for this
# assistant's answers (a few cited paragraphs), not a token-budget squeeze.
MAX_OUTPUT_TOKENS = 1024

# Low, not zero: a legal assistant answering from fixed retrieved text should
# give the same answer to the same question every time, not vary run to run.
# Observed live: on a question with no genuinely relevant retrieved context,
# the same call at each provider's default temperature sometimes correctly
# declined and sometimes confidently explained an unrelated article as if it
# answered the question, a roughly 50/50 split across repeated identical
# calls. Zero is avoided since some models loop or degrade at temperature 0.
TEMPERATURE = 0.1


@dataclasses.dataclass
class ProviderResponse:
    provider: str
    model: str
    text: str | None
    prompt_tokens: int
    completion_tokens: int
    ttft_seconds: float | None
    total_seconds: float
    cost_usd: float
    error_type: str | None = None  # None | "rate_limit" | "timeout" | "malformed_output" | "empty_response" | "other"
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.error_type is None and bool(self.text)


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def _call(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int, float | None]:
        """Return (text, prompt_tokens, completion_tokens, ttft_seconds_or_None).

        Raise the SDK's native exception on failure; generate() classifies it.
        """
        raise NotImplementedError

    def generate(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        from providers.pricing import estimate_cost_usd

        # only rate-limit/timeout errors are worth retrying -- an auth error
        # or a malformed response won't fix itself on attempt 2, so those
        # still fail immediately rather than wasting 2 backoff cycles first
        retrying = tenacity.Retrying(
            stop=tenacity.stop_after_attempt(3),
            wait=tenacity.wait_exponential(multiplier=1, min=1, max=8),
            retry=tenacity.retry_if_exception(lambda exc: classify_error(exc) in ("rate_limit", "timeout")),
            reraise=True,
        )

        start = time.monotonic()
        try:
            text, prompt_tokens, completion_tokens, ttft = retrying(self._call, system_prompt, user_prompt)
            total = time.monotonic() - start
            # a stream that completes without raising but yields no visible
            # text (e.g. a model that spends its whole token budget on hidden
            # reasoning) is a failure, not a successful empty answer -- see
            # MAX_OUTPUT_TOKENS above for the incident that first surfaced this
            empty = not text
            return ProviderResponse(
                provider=self.name,
                model=self.model,
                text=text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft_seconds=ttft,
                total_seconds=total,
                cost_usd=estimate_cost_usd(self.name, self.model, prompt_tokens, completion_tokens),
                error_type="empty_response" if empty else None,
                error_message="Model returned no visible text" if empty else None,
            )
        except Exception as exc:  # noqa: BLE001 - classify below, don't crash the benchmark loop
            total = time.monotonic() - start
            return ProviderResponse(
                provider=self.name,
                model=self.model,
                text=None,
                prompt_tokens=0,
                completion_tokens=0,
                ttft_seconds=None,
                total_seconds=total,
                cost_usd=0.0,
                error_type=classify_error(exc),
                error_message=str(exc),
            )


def classify_error(exc: Exception) -> str:
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    if "ratelimit" in name or "rate limit" in message or "429" in message:
        return "rate_limit"
    if "timeout" in name or "timeout" in message:
        return "timeout"
    if "api key" in message or "unauthorized" in message or "401" in message or "403" in message:
        return "auth_error"
    if isinstance(exc, (ValueError, KeyError)) or "malformed" in message or "json" in message:
        return "malformed_output"
    return "other"
