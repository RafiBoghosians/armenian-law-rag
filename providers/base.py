"""Provider-agnostic interface every LLM adapter implements.

The benchmark and the live /ask endpoint both talk only to this
interface, never to a specific SDK -- that's what makes swapping in a
4th provider later a one-file change.
"""
import dataclasses
import time
from abc import ABC, abstractmethod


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
    error_type: str | None = None  # None | "rate_limit" | "timeout" | "malformed_output" | "other"
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.error_type is None and self.text is not None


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

        start = time.monotonic()
        try:
            text, prompt_tokens, completion_tokens, ttft = self._call(system_prompt, user_prompt)
            total = time.monotonic() - start
            return ProviderResponse(
                provider=self.name,
                model=self.model,
                text=text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft_seconds=ttft,
                total_seconds=total,
                cost_usd=estimate_cost_usd(self.name, self.model, prompt_tokens, completion_tokens),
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
