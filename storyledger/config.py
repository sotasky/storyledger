"""
Configuration loader for StoryLedger.
Loads config.yaml and provides typed access to all settings.
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class Config:
    def __init__(self, path: str = "config.yaml"):
        raw = _load_yaml(path)
        self._raw = raw
        self.input = InputConfig(raw.get("input", {}))
        self.chunking = ChunkingConfig(raw.get("chunking", {}))
        self.llm = LLMConfig(raw.get("llm", {}))
        self.output = OutputConfig(raw.get("output", {}))
        self.progress = ProgressConfig(raw.get("progress", {}))
        self.logging = LoggingConfig(raw.get("logging", {}))


class InputConfig:
    def __init__(self, raw: dict):
        self.file: str = raw.get("file", "novel.txt")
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
        self.batch_size: int = raw.get("batch_size", 5)


class RateLimitConfig:
    def __init__(self, raw: dict):
        self.enabled: bool = raw.get("enabled", True)
        self.rpm: int = raw.get("rpm", 20)


class RetryConfig:
    def __init__(self, raw: dict):
        self.max_attempts: int = raw.get("max_attempts", 3)
        self.backoff_seconds: float = raw.get("backoff_seconds", 5.0)


class FallbackConfig:
    def __init__(self, raw: dict):
        self.enabled: bool = raw.get("enabled", False)
        self.chain: list[dict] = raw.get("chain", [])


class ProviderConfig:
    def __init__(self, raw: dict):
        self.model: str = raw.get("model", "")
        self.max_tokens: int = raw.get("max_tokens", 4096)
        self.api_key_env: Optional[str] = raw.get("api_key_env")
        self._api_key: Optional[str] = raw.get("api_key")
        self.base_url: Optional[str] = raw.get("base_url")

    @property
    def api_key(self) -> Optional[str]:
        if self._api_key:
            return self._api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        return None


class LLMConfig:
    def __init__(self, raw: dict):
        self.provider: str = raw.get("provider", "claude")
        self.rate_limit = RateLimitConfig(raw.get("rate_limit", {}))
        self.retry = RetryConfig(raw.get("retry", {}))
        self.fallback = FallbackConfig(raw.get("fallback", {}))
        providers_raw = raw.get("providers", {})
        self.providers: dict[str, ProviderConfig] = {
            name: ProviderConfig(cfg)
            for name, cfg in providers_raw.items()
        }

    def get_provider_config(self, name: Optional[str] = None) -> ProviderConfig:
        name = name or self.provider
        if name not in self.providers:
            raise ValueError(f"Provider '{name}' not found in config.")
        return self.providers[name]


class OutputConfig:
    def __init__(self, raw: dict):
        self.dir: str = raw.get("dir", "output")
        self.formats: list[str] = raw.get("formats", ["json", "markdown"])


class ProgressConfig:
    def __init__(self, raw: dict):
        self.dir: str = raw.get("dir", ".progress")


class LoggingConfig:
    def __init__(self, raw: dict):
        self.level: str = raw.get("level", "INFO")
