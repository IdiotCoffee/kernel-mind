"""
Provider factory for LLM providers.

Supports multiple providers with a unified interface.
"""

import os
from abc import ABC, abstractmethod
from typing import Iterator, Optional
from enum import Enum

from generation.providers.base import LLMProvider
from generation.providers.sarvam_provider import SarvamProvider


class ProviderType(str, Enum):
    """Supported LLM provider types."""
    SARVAM = "sarvam"
    OPENAI = "openai"
    OLLAMA = "ollama"
    ANTHROPIC = "anthropic"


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
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> LLMProvider:
        """Create a provider instance."""
        if provider_type not in cls._providers:
            raise ValueError(f"Unknown provider type: {provider_type}")
        
        provider_class = cls._providers[provider_type]
        return provider_class(api_key=api_key, model=model, **kwargs)
    
    @classmethod
    def create_from_env(cls, provider_type: Optional[ProviderType] = None) -> LLMProvider:
        """Create a provider from environment variables."""
        # Determine provider from env if not specified
        if provider_type is None:
            provider_name = os.getenv("LLM_PROVIDER", "sarvam").lower()
            try:
                provider_type = ProviderType(provider_name)
            except ValueError:
                provider_type = ProviderType.SARVAM
        
        # Get API key from env
        api_key_env_map = {
            ProviderType.SARVAM: "SARVAM_API_KEY",
            ProviderType.OPENAI: "OPENAI_API_KEY",
            ProviderType.ANTHROPIC: "ANTHROPIC_API_KEY",
            ProviderType.OLLAMA: None,  # Ollama doesn't need an API key
        }
        
        api_key = None
        env_var = api_key_env_map.get(provider_type)
        if env_var:
            api_key = os.getenv(env_var, "")
        
        # Get model from env
        model = os.getenv("LLM_MODEL")
        
        return cls.create(provider_type, api_key=api_key, model=model)


# Register built-in providers
ProviderFactory.register(ProviderType.SARVAM, SarvamProvider)

# TODO: Add OpenAI, Ollama, Anthropic providers when needed
# from generation.providers.openai_provider import OpenAIProvider
# from generation.providers.ollama_provider import OllamaProvider
# from generation.providers.anthropic_provider import AnthropicProvider
# ProviderFactory.register(ProviderType.OPENAI, OpenAIProvider)
# ProviderFactory.register(ProviderType.OLLAMA, OllamaProvider)
# ProviderFactory.register(ProviderType.ANTHROPIC, AnthropicProvider)