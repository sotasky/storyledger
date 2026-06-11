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
        self.state_update_batch_size: int = raw.get("state_update_batch_size", 5)
        self.chunk_overlap_tokens: int = raw.get(
            "chunk_overlap_tokens",
            raw.get("overlap_tokens", 0),
        )
        self.batch_overlap_tokens: int = raw.get("batch_overlap_tokens", 0)


class RateLimitConfig:
    def __init__(self, raw: dict):
        self.enabled: bool = raw.get("enabled", True)
        self.rpm: int      = raw.get("rpm", 20)


class RetryConfig:
    def __init__(self, raw: dict):
        self.max_attempts: int       = raw.get("max_attempts", 3)
        self.json_parse_max_attempts: int = raw.get(
            "json_parse_max_attempts",
            self.max_attempts,
        )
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
        self.dir: str = raw.get("dir", "logs")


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

    def with_overrides(
        self,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        json_mode: Optional[bool] = None,
    ) -> "ModelInstance":
        return ModelInstance(
            provider_name=self.provider,
            model_id=self.model_name,
            max_tokens=self.max_tokens if max_tokens is None else max_tokens,
            api_key_env=self.api_key_env,
            base_url=self.base_url,
            temperature=self.temperature if temperature is None else temperature,
            json_mode=self.json_mode if json_mode is None else json_mode,
        )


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
        self.task_models: dict[str, list[ModelInstance]] = self._expand_tasks(
            raw.get("tasks", {}),
            self.models,
        )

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

    def _expand_tasks(
        self,
        tasks_raw: dict,
        provider_models: list[ModelInstance],
    ) -> dict[str, list[ModelInstance]]:
        """
        Expand task routes from provider-defined models.

        Task routes must reference fully-qualified provider model ids already
        defined under llm.providers, for example "dashscope/qwen3.6-27b".
        Task-level max_tokens has higher priority than provider/model defaults.
        """
        if not tasks_raw:
            return {}

        provider_model_by_id = {model.id: model for model in provider_models}
        task_models: dict[str, list[ModelInstance]] = {}

        for task_name, task_raw in tasks_raw.items():
            if task_raw is None:
                continue
            if not isinstance(task_raw, dict):
                raise ValueError(f"llm.tasks.{task_name} must be a mapping.")

            refs_raw = task_raw.get("models", [])
            if not refs_raw:
                raise ValueError(f"llm.tasks.{task_name}.models must not be empty.")

            task_max_tokens: Optional[int] = task_raw.get("max_tokens")
            task_temperature: Optional[float] = task_raw.get("temperature")
            task_json_mode: Optional[bool] = task_raw.get("json_mode")
            expanded: list[ModelInstance] = []

            for ref_raw in refs_raw:
                ref_id, ref_max_tokens = self._parse_task_model_ref(task_name, ref_raw)
                if ref_id not in provider_model_by_id:
                    known = ", ".join(provider_model_by_id.keys())
                    raise ValueError(
                        f"llm.tasks.{task_name}.models references '{ref_id}', "
                        "but that model is not enabled under llm.providers. "
                        f"Known provider models: {known}"
                    )

                base = provider_model_by_id[ref_id]
                expanded.append(base.with_overrides(
                    max_tokens=(
                        ref_max_tokens
                        if ref_max_tokens is not None
                        else task_max_tokens
                    ),
                    temperature=task_temperature,
                    json_mode=task_json_mode,
                ))

            task_models[task_name] = expanded

        return task_models

    @staticmethod
    def _parse_task_model_ref(
        task_name: str,
        ref_raw,
    ) -> tuple[str, Optional[int]]:
        if isinstance(ref_raw, str):
            return ref_raw.strip(), None
        if isinstance(ref_raw, dict):
            ref_id = str(ref_raw.get("id", "")).strip()
            if not ref_id:
                raise ValueError(
                    f"llm.tasks.{task_name}.models contains an entry missing 'id'."
                )
            return ref_id, ref_raw.get("max_tokens")
        raise ValueError(
            f"llm.tasks.{task_name}.models entries must be strings or mappings."
        )
