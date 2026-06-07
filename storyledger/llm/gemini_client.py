"""
Google Gemini client for StoryLedger.
"""

from typing import Optional
from storyledger.llm.base import BaseLLMClient, LLMResponse
from storyledger.config import ModelInstance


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
        response = model.generate_content(
            full_prompt,
            generation_config={
                "max_output_tokens": self._max_tokens,
                **({} if self._temperature is None else {"temperature": self._temperature}),
            },
        )
        content = response.text

        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self._model_name,
        )
