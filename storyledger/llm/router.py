"""
LLM Router for StoryLedger.

Responsibilities:
- Instantiate the correct LLM client based on config
- Rate limiting (token bucket, default 20 RPM)
- Retry with exponential backoff
- Model fallback chain (optional)
"""

import time
import logging
from typing import Optional
from storyledger.llm.base import BaseLLMClient, LLMResponse
from storyledger.config import LLMConfig, ProviderConfig

logger = logging.getLogger(__name__)


# ── Token Bucket Rate Limiter ─────────────────────────────────────────────────

class TokenBucketRateLimiter:
    """
    Simple token bucket rate limiter.
    Allows up to `rpm` requests per minute.
    Blocks (sleep) when the bucket is empty.
    """

    def __init__(self, rpm: int):
        self.rpm = rpm
        self._interval = 60.0 / rpm   # seconds per request
        self._last_request_time: float = 0.0

    def acquire(self):
        """Block until a request slot is available."""
        now = time.monotonic()
        elapsed = now - self._last_request_time
        wait = self._interval - elapsed
        if wait > 0:
            logger.debug(f"Rate limiter: sleeping {wait:.2f}s (RPM={self.rpm})")
            time.sleep(wait)
        self._last_request_time = time.monotonic()


# ── Client Factory ────────────────────────────────────────────────────────────

def build_client(provider: str, config: LLMConfig) -> BaseLLMClient:
    """Instantiate an LLM client for the given provider name."""
    from storyledger.llm.claude_client import ClaudeClient
    from storyledger.llm.openai_client import OpenAIClient
    from storyledger.llm.gemini_client import GeminiClient

    provider_config = config.get_provider_config(provider)

    if provider == "claude":
        return ClaudeClient(provider_config)
    elif provider == "openai":
        return OpenAIClient(provider_config, name="openai")
    elif provider == "gemini":
        return GeminiClient(provider_config)
    elif provider == "ollama":
        return OpenAIClient(provider_config, name="ollama")
    elif provider == "deepseek":
        return OpenAIClient(provider_config, name="deepseek")
    elif provider == "nvidia":
        return OpenAIClient(provider_config, name="nvidia")
    elif provider == "openai_compatible":
        return OpenAIClient(provider_config, name="openai_compatible")
    else:
        raise ValueError(
            f"Unknown provider: '{provider}'. "
            f"Supported: claude, openai, gemini, ollama, openai_compatible"
        )


# ── LLM Router ────────────────────────────────────────────────────────────────

class LLMRouter:
    """
    Routes LLM requests through rate limiting, retry, and fallback.

    Usage:
        router = LLMRouter(config.llm)
        response = router.complete(prompt, system=system_prompt)
    """

    def __init__(self, llm_config: LLMConfig):
        self._config = llm_config
        self._primary_provider = llm_config.provider

        # Rate limiter
        if llm_config.rate_limit.enabled:
            self._rate_limiter = TokenBucketRateLimiter(llm_config.rate_limit.rpm)
            logger.info(f"Rate limiter enabled: {llm_config.rate_limit.rpm} RPM")
        else:
            self._rate_limiter = None

        # Build primary client
        self._primary_client = build_client(self._primary_provider, llm_config)

        # Build fallback clients (only if enabled)
        self._fallback_clients: list[BaseLLMClient] = []
        if llm_config.fallback.enabled:
            for entry in llm_config.fallback.chain:
                provider = entry.get("provider")
                if provider == self._primary_provider:
                    continue  # skip duplicate of primary
                try:
                    client = build_client(provider, llm_config)
                    self._fallback_clients.append(client)
                    logger.info(f"Fallback client registered: {provider}")
                except Exception as e:
                    logger.warning(f"Could not init fallback provider '{provider}': {e}")

    def complete(self, prompt: str, system: Optional[str] = None) -> LLMResponse:
        """
        Send a prompt with retry + fallback handling.
        """
        clients = [self._primary_client] + self._fallback_clients

        last_error: Exception = None
        for client_idx, client in enumerate(clients):
            is_fallback = client_idx > 0
            if is_fallback:
                logger.warning(
                    f"Falling back to provider: {client.provider_name}"
                )

            for attempt in range(1, self._config.retry.max_attempts + 1):
                try:
                    if self._rate_limiter:
                        self._rate_limiter.acquire()

                    logger.debug(
                        f"LLM request | provider={client.provider_name} "
                        f"attempt={attempt}/{self._config.retry.max_attempts}"
                    )
                    response = client.complete(prompt, system=system)
                    return response

                except Exception as e:
                    last_error = e
                    backoff = self._config.retry.backoff_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        f"LLM error [{client.provider_name}] attempt {attempt}: {e}. "
                        f"{'Retrying in ' + str(backoff) + 's' if attempt < self._config.retry.max_attempts else 'Max retries reached.'}"
                    )
                    if attempt < self._config.retry.max_attempts:
                        time.sleep(backoff)

        raise RuntimeError(
            f"All LLM providers failed after retries. Last error: {last_error}"
        )
