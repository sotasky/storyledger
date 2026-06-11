"""
Anthropic Claude client for StoryLedger.
"""

import logging
import time
from typing import Optional
from storyledger.llm.base import BaseLLMClient, LLMResponse
from storyledger.config import ModelInstance

logger = logging.getLogger(__name__)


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

        start = time.perf_counter()
        logger.debug(
            "External SDK call start | provider=%s model=%s prompt_chars=%s system_chars=%s",
            self.provider_name,
            self._model,
            len(prompt or ""),
            len(system or ""),
        )
        try:
            response = self._client.messages.create(**kwargs)
        except Exception:
            logger.debug(
                "External SDK call failed | provider=%s model=%s elapsed=%.3fs",
                self.provider_name,
                self._model,
                time.perf_counter() - start,
                exc_info=True,
            )
            raise
        logger.debug(
            "External SDK call end | provider=%s model=%s elapsed=%.3fs",
            self.provider_name,
            self._model,
            time.perf_counter() - start,
        )
        content = response.content[0].text

        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self._model,
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
        )
