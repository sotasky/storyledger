"""
Google Gemini client for StoryLedger.
"""

import logging
import time
from typing import Optional
from storyledger.llm.base import BaseLLMClient, LLMResponse
from storyledger.config import ModelInstance

logger = logging.getLogger(__name__)


class GeminiClient(BaseLLMClient):
    def __init__(self, config: ModelInstance):
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError(
                "google-generativeai package not installed. "
                "Run: pip install google-generativeai"
            )

        api_key = config.api_key
        if not api_key:
            raise ValueError(
                f"Gemini API key not found. "
                f"Set the environment variable: {config.api_key_env}"
            )
        genai.configure(api_key=api_key)
        self._model_name = config.model
        self._max_tokens = config.max_tokens
        self._temperature = config.temperature
        self._genai = genai

    @property
    def provider_name(self) -> str:
        return "gemini"

    def complete(self, prompt: str, system: Optional[str] = None) -> LLMResponse:
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        model = self._genai.GenerativeModel(self._model_name)
        start = time.perf_counter()
        logger.debug(
            "External SDK call start | provider=%s model=%s prompt_chars=%s system_chars=%s",
            self.provider_name,
            self._model_name,
            len(prompt or ""),
            len(system or ""),
        )
        try:
            response = model.generate_content(
                full_prompt,
                generation_config={
                    "max_output_tokens": self._max_tokens,
                    **({} if self._temperature is None else {"temperature": self._temperature}),
                },
            )
        except Exception:
            logger.debug(
                "External SDK call failed | provider=%s model=%s elapsed=%.3fs",
                self.provider_name,
                self._model_name,
                time.perf_counter() - start,
                exc_info=True,
            )
            raise
        logger.debug(
            "External SDK call end | provider=%s model=%s elapsed=%.3fs",
            self.provider_name,
            self._model_name,
            time.perf_counter() - start,
        )
        content = response.text

        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self._model_name,
        )
