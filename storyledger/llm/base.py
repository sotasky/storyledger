"""
Base LLM client interface for StoryLedger.

To add a new provider:
1. Create a new file in storyledger/llm/
2. Subclass BaseLLMClient
3. Implement complete() and provider_name
4. Register in storyledger/llm/router.py
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMResponse:
    content: str
    provider: str
    model: str
    model_id: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


class BaseLLMClient(ABC):
    """Abstract base for all LLM provider clients."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Unique identifier for this provider (e.g. 'claude', 'openai')."""
        ...

    @abstractmethod
    def complete(self, prompt: str, system: Optional[str] = None) -> LLMResponse:
        """
        Send a prompt and return the model's response.

        Args:
            prompt: User message.
            system: Optional system prompt.

        Returns:
            LLMResponse with content and usage metadata.
        """
        ...
