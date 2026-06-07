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
import queue
import threading
from collections import deque
from typing import Optional

from storyledger.llm.base import BaseLLMClient, LLMResponse
from storyledger.config import LLMConfig, ModelInstance

logger = logging.getLogger(__name__)
_GRACEFUL_STOP_REQUESTED = threading.Event()


def request_graceful_stop(context: str = ""):
    if not _GRACEFUL_STOP_REQUESTED.is_set():
        _GRACEFUL_STOP_REQUESTED.set()
        logger.warning(
            "Graceful stop requested%s. Waiting for the current LLM request to "
            "finish and be saved. Press Ctrl+C again to force exit.",
            f" during {context}" if context else "",
        )


def graceful_stop_requested() -> bool:
    return _GRACEFUL_STOP_REQUESTED.is_set()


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

def _complete_interruptibly(
    client: BaseLLMClient,
    prompt: str,
    system: Optional[str],
    context: Optional[str] = None,
) -> LLMResponse:
    """
    Run the blocking SDK request off the main thread.

    First Ctrl+C requests a graceful stop and keeps waiting for the current LLM
    result so it can be parsed and saved. A second Ctrl+C forces interruption.
    """
    result_queue: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)

    def worker():
        try:
            response = client.complete(prompt, system=system)
        except BaseException as exc:
            result_queue.put(("error", exc))
        else:
            result_queue.put(("ok", response))

    thread = threading.Thread(
        target=worker,
        name="storyledger-llm-request",
        daemon=True,
    )
    thread.start()

    while True:
        try:
            status, payload = result_queue.get(timeout=0.2)
            break
        except queue.Empty:
            continue
        except KeyboardInterrupt:
            if graceful_stop_requested():
                logger.warning("Second Ctrl+C received; forcing interruption.")
                raise
            request_graceful_stop(context or "")
            continue

    if status == "ok":
        return payload  # type: ignore[return-value]
    if isinstance(payload, BaseException):
        raise payload
    raise RuntimeError(f"LLM worker failed with non-exception payload: {payload}")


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
        self._default_registry = ModelRegistry()
        self._task_registries: dict[str, ModelRegistry] = {}

        if llm_config.rate_limit.enabled:
            self._rate_limiter: Optional[TokenBucketRateLimiter] = \
                TokenBucketRateLimiter(llm_config.rate_limit.rpm)
            logger.info(f"Rate limiter enabled: {llm_config.rate_limit.rpm} RPM")
        else:
            self._rate_limiter = None

        for model in llm_config.models:
            try:
                client = build_client_for_model(model)
                self._default_registry.register(model, client)
                logger.info(f"Model registered: {model.id}")
            except Exception as e:
                logger.warning(f"Could not init model '{model.id}': {e} — skipped.", e)

        if len(self._default_registry) == 0:
            raise RuntimeError(
                "No usable models could be initialized. Check your config and API keys."
            )
        active = self._default_registry.peek()
        if active:
            logger.info(
                "Initial LLM model | provider=%s model=%s id=%s",
                active.model.provider,
                active.model.model,
                active.model.id,
            )
        for task_name, task_models in llm_config.task_models.items():
            registry = ModelRegistry()
            for model in task_models:
                try:
                    client = build_client_for_model(model)
                    registry.register(model, client)
                    logger.info(
                        "Model registered | route=%s id=%s max_tokens=%s temperature=%s",
                        task_name,
                        model.id,
                        model.max_tokens,
                        model.temperature,
                    )
                except Exception as e:
                    logger.warning(
                        f"Could not init model '{model.id}' for route '{task_name}': {e}"
                    )
            if len(registry) == 0:
                raise RuntimeError(
                    f"No usable models could be initialized for task '{task_name}'."
                )
            self._task_registries[task_name] = registry
            active = registry.peek()
            if active:
                logger.info(
                    "Initial LLM model | route=%s provider=%s model=%s id=%s",
                    task_name,
                    active.model.provider,
                    active.model.model,
                    active.model.id,
                )

    def _registry_for_task(self, task: Optional[str]) -> tuple[str, ModelRegistry]:
        if task and task in self._task_registries:
            return task, self._task_registries[task]
        return "default", self._default_registry

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        context: Optional[str] = None,
        task: Optional[str] = None,
    ) -> LLMResponse:
        retry_cfg = self._config.retry
        route_name, registry = self._registry_for_task(task)

        while True:
            entry = registry.peek()
            if entry is None:
                raise RuntimeError(
                    f"All models for route '{route_name}' have been deregistered "
                    "after repeated failures. Check your API keys and model availability."
                )

            try:
                if self._rate_limiter:
                    self._rate_limiter.acquire()

                logger.info(
                    "LLM request | route=%s context=%s provider=%s model=%s attempt=%s/%s "
                    "max_tokens=%s temperature=%s json_mode=%s prompt_chars=%s system_chars=%s",
                    route_name,
                    context or "-",
                    entry.model.provider,
                    entry.model.model,
                    entry.fail_count + 1,
                    retry_cfg.max_attempts,
                    entry.model.max_tokens,
                    entry.model.temperature,
                    entry.model.json_mode,
                    len(prompt or ""),
                    len(system or ""),
                )
                response = _complete_interruptibly(
                    entry.client,
                    prompt,
                    system,
                    context=context,
                )
                logger.info(
                    "LLM response | route=%s context=%s provider=%s model=%s "
                    "prompt_tokens=%s completion_tokens=%s response_chars=%s",
                    route_name,
                    context or "-",
                    response.provider,
                    response.model,
                    response.prompt_tokens,
                    response.completion_tokens,
                    len(response.content or ""),
                )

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
                        f"LLM failed | route={route_name} context={context or '-'} "
                        f"model={entry.model.id} "
                        f"failures={entry.fail_count}: {e} "
                        f"— deregistering, switching to next model."
                    )
                    registry.pop()
                    if len(registry) == 0:
                        raise RuntimeError(
                            f"All models exhausted for route '{route_name}'. "
                            f"Last error on {entry.model.id}: {e}"
                        )
                    next_entry = registry.peek()
                    logger.info(
                        "Now using model for route %s: %s",
                        route_name,
                        next_entry.model.id,
                    )
                else:
                    logger.warning(
                        f"LLM failed | route={route_name} context={context or '-'} "
                        f"model={entry.model.id} "
                        f"attempt={entry.fail_count}/{retry_cfg.max_attempts}: {e} "
                        f"— retrying in {backoff:.1f}s."
                    )
                    time.sleep(backoff)
