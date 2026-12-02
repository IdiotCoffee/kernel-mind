from types import SimpleNamespace

from kernel_mind.generation.providers import openai_provider
from kernel_mind.generation.providers.openai_provider import OpenAIProvider


class FakeClient:
    def __init__(self):
        self.calls = []
        self.responses = SimpleNamespace(create=self._create_response)
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create_chat_completion)
        )

    def _create_response(self, **kwargs):
        self.calls.append(("responses", kwargs))
        if kwargs["stream"]:
            return iter([SimpleNamespace(type="response.output_text.delta", delta="ok")])
        return SimpleNamespace(output_text="ok")

    def _create_chat_completion(self, **kwargs):
        self.calls.append(("chat", kwargs))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
        )


def test_luna_uses_responses_api_and_selected_effort(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(openai_provider, "OpenAI", lambda api_key: client)
    provider = OpenAIProvider("test-key", "gpt-6-luna")

    assert provider.generate("prompt", reasoning_effort="low") == "ok"
    endpoint, arguments = client.calls[0]
    assert endpoint == "responses"
    assert arguments["reasoning"] == {"effort": "low"}
    assert arguments["store"] is False
    assert "temperature" not in arguments
    assert "".join(provider.generate("prompt", stream=True)) == "ok"


def test_existing_openai_models_keep_chat_completions(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(openai_provider, "OpenAI", lambda api_key: client)
    provider = OpenAIProvider("test-key", "gpt-4o-mini")

    assert provider.generate("prompt") == "ok"
    endpoint, arguments = client.calls[0]
    assert endpoint == "chat"
    assert arguments["temperature"] == 0.1
