from __future__ import annotations

"""
Configuration loader for StoryLedger.
"""

import os
import yaml
from typing import Optional


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class Config:
    def __init__(self, path: str = "config.yaml"):
        raw = _load_yaml(path)
        self.input    = InputConfig(raw.get("input", {}))
        self.chunking = ChunkingConfig(raw.get("chunking", {}))
        self.llm      = LLMConfig(raw.get("llm", {}))
        self.story_state = StoryStateConfig(raw.get("story_state", {}))
        self.output   = OutputConfig(raw.get("output", {}))
        self.progress = ProgressConfig(raw.get("progress", {}))
        self.logging  = LoggingConfig(raw.get("logging", {}))


# ── Leaf configs ──────────────────────────────────────────────────────────────

class InputConfig:
    def __init__(self, raw: dict):
        self.file: str     = raw.get("file", "novel.txt")
        self.encoding: str = raw.get("encoding", "utf-8")


class ChunkingConfig:
    def __init__(self, raw: dict):
        self.chapter_patterns: list[str] = raw.get("chapter_patterns", [
            r'第[零一二三四五六七八九十百千万\d]+章',
            r'第[零一二三四五六七八九十百千万\d]+节',
            r'Chapter\s+\d+',
            r'CHAPTER\s+\d+',
        ])
        self.chunk_tokens: int = raw.get("chunk_tokens", 2000)
        self.batch_size: int   = raw.get("batch_size", 5)
        self.overlap_tokens: int = raw.get("overlap_tokens", 200)


class RateLimitConfig:
    def __init__(self, raw: dict):
        self.enabled: bool = raw.get("enabled", True)
        self.rpm: int      = raw.get("rpm", 20)


class RetryConfig:
    def __init__(self, raw: dict):
        self.max_attempts: int       = raw.get("max_attempts", 3)
        self.backoff_seconds: float  = raw.get("backoff_seconds", 5.0)


class GenerationConfig:
    def __init__(self, raw: dict):
        self.temperature: Optional[float] = raw.get("temperature", 0)
        self.json_mode: bool = raw.get("json_mode", True)


class StoryStateConfig:
    def __init__(self, raw: dict):
        self.enabled: bool = raw.get("enabled", False)


class OutputConfig:
    def __init__(self, raw: dict):
        self.dir: str           = raw.get("dir", "output")
        self.formats: list[str] = raw.get("formats", ["json", "markdown"])


class ProgressConfig:
    def __init__(self, raw: dict):
        self.dir: str = raw.get("dir", ".progress")


class LoggingConfig:
    def __init__(self, raw: dict):
        self.level: str = raw.get("level", "INFO")


# ── Model Instance ────────────────────────────────────────────────────────────

# Built-in default endpoints per provider name.
# None means the client uses its own SDK default (no base_url needed).
_BUILTIN_ENDPOINTS: dict[str, Optional[str]] = {
    "claude":            None,
    "openai":            None,
    "deepseek":          "https://api.deepseek.com/v1",
    "nvidia":            "https://integrate.api.nvidia.com/v1",
    "gemini":            None,
    "ollama":            "http://localhost:11434/v1",
    "openai_compatible": None,   # must be set explicitly in config
}


class ModelInstance:
    """
    A single routable model, fully resolved with its provider context.

    Fully-qualified id: <provider_name>/<model_id>
    Examples:
      claude/claude-sonnet-4-20250514
      nvidia/meta/llama-3.1-70b-instruct     (model id itself contains '/')
      deepseek/deepseek-chat
    """

    def __init__(
        self,
        provider_name: str,
        model_id: str,
        max_tokens: int,
        api_key_env: Optional[str],
        base_url: Optional[str],
        temperature: Optional[float],
        json_mode: bool,
    ):
        self.provider: str              = provider_name
        self.model_name: str            = model_id          # as-is, passed to API
        self.id: str                    = f"{provider_name}/{model_id}"
        self.max_tokens: int            = max_tokens
        self.api_key_env: Optional[str] = api_key_env
        self.base_url: Optional[str]    = base_url
        self.temperature: Optional[float] = temperature
        self.json_mode: bool = json_mode

    @property
    def api_key(self) -> Optional[str]:
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        return None
    
    @property
    def model(self) -> str:
        return self.model_name

    def __repr__(self) -> str:
        return f"ModelInstance(id={self.id})"


# ── LLM Config ────────────────────────────────────────────────────────────────

class LLMConfig:
    """
    Parses the llm section and expands providers → flat ordered ModelInstance list.

    Resolution order for inherited fields (model > provider > built-in):
      api_key_env  : model.api_key_env  OR  provider.api_key_env
      base_url     : model.base_url     OR  provider.endpoint  OR  built-in default
    """

    def __init__(self, raw: dict):
        self.rate_limit = RateLimitConfig(raw.get("rate_limit", {}))
        self.retry      = RetryConfig(raw.get("retry", {}))
        self.generation = GenerationConfig(raw.get("generation", {}))
        self.models: list[ModelInstance] = self._expand(raw.get("providers", {}))

        if not self.models:
            raise ValueError(
                "No enabled models found. "
                "Check that at least one provider and model has enabled: true in config.yaml."
            )

    def _expand(self, providers_raw: dict) -> list[ModelInstance]:
        """
        Walk providers in config order, expand each enabled model into a
        ModelInstance. Provider-disabled or model-disabled entries are skipped.
        """
        instances: list[ModelInstance] = []

        for provider_name, p_raw in providers_raw.items():
            if p_raw is None:
                continue

            # Provider-level enable (default true)
            if not p_raw.get("enabled", True):
                continue

            p_endpoint:    Optional[str] = p_raw.get("endpoint")
            p_api_key_env: Optional[str] = p_raw.get("api_key_env")
            p_temperature: Optional[float] = p_raw.get("temperature", self.generation.temperature)
            p_json_mode: bool = p_raw.get("json_mode", self.generation.json_mode)
            builtin_url:   Optional[str] = _BUILTIN_ENDPOINTS.get(provider_name)

            for m_raw in p_raw.get("models", []):
                # Model-level enable (default true)
                if not m_raw.get("enabled", True):
                    continue

                model_id   = m_raw.get("id", "").strip()
                if not model_id:
                    raise ValueError(
                        f"Provider '{provider_name}' has a model entry missing 'id'."
                    )

                max_tokens = m_raw.get("max_tokens", 4096)
                temperature = m_raw.get("temperature", p_temperature)
                json_mode = m_raw.get("json_mode", p_json_mode)

                # api_key_env: model overrides provider
                api_key_env = m_raw.get("api_key_env") or p_api_key_env

                # base_url: model.base_url > provider.endpoint > built-in
                base_url = m_raw.get("base_url") or p_endpoint or builtin_url

                instances.append(ModelInstance(
                    provider_name=provider_name,
                    model_id=model_id,
                    max_tokens=max_tokens,
                    api_key_env=api_key_env,
                    base_url=base_url,
                    temperature=temperature,
                    json_mode=json_mode,
                ))

        return instances
