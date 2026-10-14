"""
Generation module for kernel-mind.

Provides LLM providers, answer generation, and prompt templates.
"""

from kernel_mind.generation.answer_generator import AnswerGenerator
from kernel_mind.generation.prompt_loader import format_prompt, get_prompt_template, prompt_registry
from kernel_mind.generation.providers.base import LLMProvider
from kernel_mind.generation.providers.factory import ProviderFactory, ProviderType
from kernel_mind.generation.providers.sarvam_provider import SarvamProvider

__all__ = [
    "AnswerGenerator",
    "LLMProvider",
    "SarvamProvider",
    "ProviderFactory",
    "ProviderType",
    "format_prompt",
    "get_prompt_template",
    "prompt_registry",
]
