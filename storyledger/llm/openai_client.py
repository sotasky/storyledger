"""
OpenAI-compatible client for StoryLedger.
Covers: OpenAI, Ollama, local OpenAI-compatible APIs.
"""

from typing import Optional
from storyledger.llm.base import BaseLLMClient, LLMResponse
from storyledger.config import ProviderConfig


class OpenAIClient(BaseLLMClient):
    """
    Handles any OpenAI-compatible API endpoint.
    Set base_url in config for Ollama or local servers.
    """

    def __init__(self, config: ProviderConfig, name: str = "openai"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")

        self._name = name
        self._model = config.model
        self._max_tokens = config.max_tokens

        kwargs = {}
        api_key = config.api_key
        if api_key:
            kwargs["api_key"] = api_key
        elif name == "ollama":
            kwargs["api_key"] = "ollama"   # Ollama doesn't require a real key
        else:
            raise ValueError(
                f"API key not found for provider '{name}'. "
                f"Set the environment variable: {config.api_key_env}"
            )

        if config.base_url:
            kwargs["base_url"] = config.base_url

        self._client = OpenAI(**kwargs)

    @property
    def provider_name(self) -> str:
        return self._name

    def complete(self, prompt: str, system: Optional[str] = None) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self._client.chat.completions.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=messages,
        )

        content = response.choices[0].message.content
        usage = response.usage

        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self._model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )
