"""
Sarvam AI provider for kernel-mind.
"""

from collections.abc import Iterator

from sarvamai import SarvamAI

from kernel_mind.generation.providers.base import LLMProvider


class SarvamProvider(LLMProvider):
    """Sarvam AI LLM provider."""

    def __init__(self, api_key: str, model: str = "sarvam-105b"):
        self.client = SarvamAI(api_subscription_key=api_key)
        self.model = model

    def generate(self, prompt: str, stream: bool = False) -> str | Iterator[str]:
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": prompt},
        ]

        response = self.client.chat.completions(  # type: ignore
            messages=messages,
            model=self.model,
            stream=stream,
            reasoning_effort=None,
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
