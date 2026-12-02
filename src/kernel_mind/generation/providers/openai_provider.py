"""OpenAI provider for KernelMind."""

from collections.abc import Iterator

from openai import OpenAI

from kernel_mind.generation.providers.base import LLMProvider


class OpenAIProvider(LLMProvider):
    """OpenAI provider with a Responses API path for GPT-6 Luna."""

    def __init__(self, api_key: str, model: str | None = None):
        self.client = OpenAI(api_key=api_key)
        self.model = model or "gpt-6-luna"

    def generate(
        self, prompt: str, stream: bool = False, reasoning_effort: str = "low"
    ) -> str | Iterator[str]:
        if self.model == "gpt-6-luna":
            response = self.client.responses.create(
                model=self.model,
                instructions=self._system_prompt(),
                input=prompt,
                reasoning={"effort": reasoning_effort},
                store=False,
                stream=stream,
            )
            if stream:
                return self._stream_responses(response)
            return response.output_text

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": prompt},
            ],
            stream=stream,
            temperature=0.1,
        )
        if stream:
            return self._stream_chat_completions(response)
        return response.choices[0].message.content

    def _system_prompt(self) -> str:
        return (
            "You are a repository reasoning assistant.\n\n"
            "Answer ONLY using the provided repository context.\n\n"
            "Do not hallucinate APIs or workflows."
        )

    def _stream_responses(self, response) -> Iterator[str]:
        for event in response:
            if getattr(event, "type", None) == "response.output_text.delta":
                yield event.delta

    def _stream_chat_completions(self, response) -> Iterator[str]:
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content
