from providers.base import LLMProvider, ProviderResponse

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
        else:
            raise ValueError(f"Unknown provider: {name}")
    return _REGISTRY[name]


ALL_PROVIDERS = ["gemini", "groq", "mistral"]

__all__ = ["LLMProvider", "ProviderResponse", "get_provider", "ALL_PROVIDERS"]
