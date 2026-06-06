from __future__ import annotations

"""
LLM Router for StoryLedger.

Model registry with peek/pop semantics:
  - Always use the head model (peek)
  - On failure: increment fail counter, sleep backoff
  - When fail counter reaches max_attempts: pop and deregister the head model
  - If registry is empty: raise RuntimeError and stop

Rate limiting is global across all models (one shared token bucket).
"""

import time
import logging
from collections import deque
from typing import Optional

from storyledger.llm.base import BaseLLMClient, LLMResponse
from storyledger.config import LLMConfig, ModelInstance

logger = logging.getLogger(__name__)


# ── Rate Limiter ──────────────────────────────────────────────────────────────

class TokenBucketRateLimiter:
    def __init__(self, rpm: int):
        self.rpm = rpm
        self._interval = 60.0 / rpm
        self._last: float = 0.0

    def acquire(self):
        wait = self._interval - (time.monotonic() - self._last)
        if wait > 0:
            logger.debug(f"Rate limiter: sleeping {wait:.2f}s (RPM={self.rpm})")
            time.sleep(wait)
        self._last = time.monotonic()


# ── Model Registry ────────────────────────────────────────────────────────────

class _ModelEntry:
    def __init__(self, model: ModelInstance, client: BaseLLMClient):
        self.model = model
        self.client = client
        self.fail_count: int = 0


class ModelRegistry:
    """
    Ordered registry with peek/pop semantics.

    peek() → always returns the current head entry (same model every time)
    pop()  → permanently removes the head; next peek() returns the new head
    """

    def __init__(self):
        self._queue: deque[_ModelEntry] = deque()

    def register(self, model: ModelInstance, client: BaseLLMClient):
        self._queue.append(_ModelEntry(model, client))

    def peek(self) -> Optional[_ModelEntry]:
        return self._queue[0] if self._queue else None

    def pop(self) -> Optional[_ModelEntry]:
        return self._queue.popleft() if self._queue else None

    def __len__(self):
        return len(self._queue)


# ── Client Factory ────────────────────────────────────────────────────────────

def build_client_for_model(model: ModelInstance) -> BaseLLMClient:
    from storyledger.llm.claude_client import ClaudeClient
    from storyledger.llm.openai_client import OpenAIClient
    from storyledger.llm.gemini_client import GeminiClient

    p = model.provider
    if p == "claude":
        return ClaudeClient(model)
    elif p == "gemini":
        return GeminiClient(model)
    elif p in ("openai", "deepseek", "nvidia", "ollama", "openai_compatible", "dashscope"):
        return OpenAIClient(model)
    else:
        raise ValueError(
            f"Unknown provider '{p}' in model id '{model.id}'. "
            f"Supported: claude, openai, deepseek, nvidia, gemini, ollama, openai_compatible"
        )


# ── LLM Router ────────────────────────────────────────────────────────────────

class LLMRouter:
    """
    Routes requests through a ModelRegistry using peek/pop semantics.

    Per request:
      1. peek() the head model
      2. Try the request
      3a. Success → reset fail counter, return response
      3b. Failure → increment fail counter + backoff sleep
          if fail_count >= max_attempts → pop() and deregister head model
      4. If registry empty → RuntimeError
    """

    def __init__(self, llm_config: LLMConfig):
        self._config = llm_config
        self._registry = ModelRegistry()

        if llm_config.rate_limit.enabled:
            self._rate_limiter: Optional[TokenBucketRateLimiter] = \
                TokenBucketRateLimiter(llm_config.rate_limit.rpm)
            logger.info(f"Rate limiter enabled: {llm_config.rate_limit.rpm} RPM")
        else:
            self._rate_limiter = None

        for model in llm_config.models:
            try:
                client = build_client_for_model(model)
                self._registry.register(model, client)
                logger.info(f"Model registered: {model.id}")
            except Exception as e:
                logger.warning(f"Could not init model '{model.id}': {e} — skipped.", e)

        if len(self._registry) == 0:
            raise RuntimeError(
                "No usable models could be initialized. Check your config and API keys."
            )

    def complete(self, prompt: str, system: Optional[str] = None) -> LLMResponse:
        retry_cfg = self._config.retry

        while True:
            entry = self._registry.peek()
            if entry is None:
                raise RuntimeError(
                    "All models have been deregistered after repeated failures. "
                    "Check your API keys and model availability."
                )

            try:
                if self._rate_limiter:
                    self._rate_limiter.acquire()

                logger.debug(f"LLM request | model={entry.model.id} fail_count={entry.fail_count}")
                response = entry.client.complete(prompt, system=system)

                # Success: reset fail counter, keep at head
                if entry.fail_count > 0:
                    logger.info(f"Model {entry.model.id} recovered after {entry.fail_count} failure(s).")
                entry.fail_count = 0
                return response

            except Exception as e:
                entry.fail_count += 1
                backoff = retry_cfg.backoff_seconds * (2 ** (entry.fail_count - 1))

                if entry.fail_count >= retry_cfg.max_attempts:
                    logger.warning(
                        f"Model {entry.model.id} failed {entry.fail_count} time(s): {e} "
                        f"— deregistering, switching to next model."
                    )
                    self._registry.pop()
                    if len(self._registry) == 0:
                        raise RuntimeError(
                            f"All models exhausted. Last error on {entry.model.id}: {e}"
                        )
                    next_entry = self._registry.peek()
                    logger.info(f"Now using model: {next_entry.model.id}")
                else:
                    logger.warning(
                        f"Model {entry.model.id} failed ({entry.fail_count}/{retry_cfg.max_attempts}): {e} "
                        f"— retrying in {backoff:.1f}s."
                    )
                    time.sleep(backoff)
