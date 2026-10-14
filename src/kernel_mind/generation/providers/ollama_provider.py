"""
Ollama provider for kernel-mind (local models).
"""

import os
from collections.abc import Iterator

import ollama

from kernel_mind.generation.providers.base import LLMProvider


class OllamaProvider(LLMProvider):
    """Ollama LLM provider for local models."""

    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str | None = None,
    ):
        self.model = model
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.client = ollama.Client(host=self.base_url)

    def generate(self, prompt: str, stream: bool = False) -> str | Iterator[str]:
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": prompt},
        ]

        response = self.client.chat(
            model=self.model,
            messages=messages,
            stream=stream,
            options={"temperature": 0.1},
        )

        if stream:
            return self._stream_response(response)

        return response["message"]["content"]

    def _system_prompt(self) -> str:
        return """
You are a repository reasoning assistant.

Answer ONLY using the provided repository context.

Do not hallucinate APIs or workflows.
"""

    def _stream_response(self, response) -> Iterator[str]:
        for chunk in response:
            if not chunk.get("message"):
                continue

            content = chunk["message"].get("content")

            if content:
                yield content
