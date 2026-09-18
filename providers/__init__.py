from providers.base import LLMProvider, ProviderResponse, classify_error

_REGISTRY = {}


def get_provider(name: str) -> LLMProvider:
    if name not in _REGISTRY:
        if name == "gemini":
            from providers.gemini_provider import GeminiProvider
            _REGISTRY[name] = GeminiProvider()
        elif name == "groq":
            from providers.groq_provider import GroqProvider
            _REGISTRY[name] = GroqProvider()
        elif name == "mistral":
            from providers.mistral_provider import MistralProvider
            _REGISTRY[name] = MistralProvider()
        elif name == "grok":
            from providers.grok_provider import GrokProvider
            _REGISTRY[name] = GrokProvider()
        else:
            raise ValueError(f"Unknown provider: {name}")
    return _REGISTRY[name]


def safe_generate(name: str, system_prompt: str, user_prompt: str) -> ProviderResponse:
    """Like get_provider(name).generate(...), but a missing/invalid API key or
    other client-construction failure is reported as a normal ProviderResponse
    error instead of crashing the caller -- construction happens lazily on
    first use per provider, so this is the only place that failure can occur."""
    try:
        provider = get_provider(name)
    except Exception as exc:  # noqa: BLE001 - classify below, don't crash the caller
        return ProviderResponse(
            provider=name,
            model="unknown",
            text=None,
            prompt_tokens=0,
            completion_tokens=0,
            ttft_seconds=None,
            total_seconds=0.0,
            cost_usd=0.0,
            error_type=classify_error(exc),
            error_message=str(exc),
        )
    return provider.generate(system_prompt, user_prompt)


ALL_PROVIDERS = ["gemini", "groq", "mistral", "grok"]

# Display labels naming each provider's actual company -- "Groq" (GroqCloud,
# an inference-hardware company) and "Grok" (xAI's model) are easy to
# conflate by name alone, so every user-facing listing spells this out.
PROVIDER_LABELS = {
    "gemini": "Gemini (Google)",
    "groq": "Groq (GroqCloud -- hosts Llama/Mixtral/Qwen)",
    "mistral": "Mistral (Mistral AI)",
    "grok": "Grok (xAI)",
}

__all__ = ["LLMProvider", "ProviderResponse", "get_provider", "safe_generate", "ALL_PROVIDERS", "PROVIDER_LABELS"]
