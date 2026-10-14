"""
OpenAI provider for kernel-mind.
"""

from collections.abc import Iterator

from openai import OpenAI

from kernel_mind.generation.providers.base import LLMProvider


class OpenAIProvider(LLMProvider):
    """OpenAI LLM provider."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, prompt: str, stream: bool = False) -> str | Iterator[str]:
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": prompt},
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=stream,
            temperature=0.1,
        )

        if stream:
            return self._stream_response(response)

        return response.choices[0].message.content

    def _system_prompt(self) -> str:
        return """
You are a repository reasoning assistant.

Answer ONLY using the provided repository context.

Do not hallucinate APIs or workflows.
"""

    def _stream_response(self, response) -> Iterator[str]:
        for chunk in response:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            if not delta:
                continue

            content = delta.content

            if content:
                yield content
