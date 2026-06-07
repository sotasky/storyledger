"""
Anthropic Claude client for StoryLedger.
"""

from typing import Optional
from storyledger.llm.base import BaseLLMClient, LLMResponse
from storyledger.config import ModelInstance


class ClaudeClient(BaseLLMClient):
    def __init__(self, config: ModelInstance):
        try:
            import anthropic
        except ImportError:
            raise ImportError("anthropic package not installed. Run: pip install anthropic")

        api_key = config.api_key
        if not api_key:
            raise ValueError(
                f"Anthropic API key not found. "
                f"Set the environment variable: {config.api_key_env}"
            )
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = config.model
        self._max_tokens = config.max_tokens
        self._temperature = config.temperature

    @property
    def provider_name(self) -> str:
        return "claude"

    def complete(self, prompt: str, system: Optional[str] = None) -> LLMResponse:
        kwargs = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self._temperature is not None:
            kwargs["temperature"] = self._temperature
        if system:
            kwargs["system"] = system

        response = self._client.messages.create(**kwargs)
        content = response.content[0].text

        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self._model,
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
        )
