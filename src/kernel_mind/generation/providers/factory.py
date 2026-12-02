"""
Provider factory for LLM providers.

Supports multiple providers with a unified interface.
"""

import os
from enum import Enum

from kernel_mind.generation.providers.base import LLMProvider
from kernel_mind.generation.providers.ollama_provider import OllamaProvider
from kernel_mind.generation.providers.openai_provider import OpenAIProvider
from kernel_mind.generation.providers.sarvam_provider import SarvamProvider


class ProviderType(str, Enum):
    """Supported LLM provider types."""
    SARVAM = "sarvam"
    OPENAI = "openai"
    OLLAMA = "ollama"


DEFAULT_MODELS = {
    ProviderType.SARVAM: "sarvam-105b",
    ProviderType.OPENAI: "gpt-6-luna",
    ProviderType.OLLAMA: "llama3.1",
}


def default_model_for_provider(provider_type: str | ProviderType) -> str:
    if isinstance(provider_type, str):
        provider_type = ProviderType(provider_type.lower())
    return DEFAULT_MODELS[provider_type]


class ProviderFactory:
    """Factory for creating LLM provider instances."""

    _providers = {}

    @classmethod
    def register(cls, provider_type: ProviderType, provider_class):
        """Register a provider class."""
        cls._providers[provider_type] = provider_class

    @classmethod
    def create(
        cls,
        provider_type: ProviderType,
        api_key: str | None = None,
        model: str | None = None,
        **kwargs
    ) -> LLMProvider:
        """Create a provider instance."""
        if isinstance(provider_type, str):
            provider_type = ProviderType(provider_type)

        if provider_type not in cls._providers:
            raise ValueError(f"Unknown provider type: {provider_type}")

        provider_class = cls._providers[provider_type]
        model = model or default_model_for_provider(provider_type)

        if provider_type == ProviderType.OLLAMA:
            return provider_class(model=model, **kwargs)

        return provider_class(api_key=api_key, model=model, **kwargs)

    @classmethod
    def create_from_env(cls, provider_type: ProviderType | None = None) -> LLMProvider:
        """Create a provider from environment variables."""
        # Determine provider from env if not specified
        if provider_type is None:
            provider_name = os.getenv("LLM_PROVIDER", "ollama").lower()
            try:
                provider_type = ProviderType(provider_name)
            except ValueError:
                provider_type = ProviderType.OLLAMA

        # Get API key from env
        api_key_env_map = {
            ProviderType.SARVAM: "SARVAM_API_KEY",
            ProviderType.OPENAI: "OPENAI_API_KEY",
            ProviderType.OLLAMA: None,  # Ollama doesn't need an API key
        }

        api_key = None
        env_var = api_key_env_map.get(provider_type)
        if env_var:
            api_key = os.getenv(env_var, "")

        # Get model from env
        model = os.getenv("LLM_MODEL") or default_model_for_provider(provider_type)

        # Get Ollama base URL
        base_url = os.getenv("OLLAMA_BASE_URL") if provider_type == ProviderType.OLLAMA else None

        if provider_type == ProviderType.OLLAMA:
            return cls.create(provider_type, model=model, base_url=base_url)

        return cls.create(provider_type, api_key=api_key, model=model)


# Register built-in providers
ProviderFactory.register(ProviderType.SARVAM, SarvamProvider)
ProviderFactory.register(ProviderType.OPENAI, OpenAIProvider)
ProviderFactory.register(ProviderType.OLLAMA, OllamaProvider)
