from __future__ import annotations

"""
Summarizer for StoryLedger.

Handles:
- Batch summarization of multiple raw chunks
- Story State update from batch summary
"""

import json
import logging
import re
from typing import Callable, Optional

from storyledger.llm.router import LLMRouter, graceful_stop_requested
from storyledger.pipeline.chunker import Chunk
from storyledger.pipeline.state_manager import StateManager
from storyledger.prompts.templates import (
    batch_summary_prompt,
    story_state_delta_prompt,
)
from storyledger.schema import SCHEMA_VERSION

logger = logging.getLogger(__name__)


class JSONParseError(ValueError):
    def __init__(self, message: str, raw_text: str):
        super().__init__(message)
        self.raw_text = raw_text


class JSONValidationError(JSONParseError):
    pass


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


def _collect_string_values(value: object) -> list[str]:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        result = []
        for item in value:
            result.extend(_collect_string_values(item))
        return result
    if isinstance(value, dict):
        result = []
        for key, item in value.items():
            if isinstance(key, str) and key.startswith("_"):
                continue
            result.extend(_collect_string_values(item))
        return result
    return []


def _chinese_output_error(data: dict) -> Optional[str]:
    text = "\n".join(_collect_string_values(data))
    if not text:
        return None

    cjk_count = len(_CJK_RE.findall(text))
    ascii_count = len(_ASCII_LETTER_RE.findall(text))
    if ascii_count >= 80 and (cjk_count < 50 or ascii_count > cjk_count * 2):
        return (
            "output language appears to be English; JSON string values must be "
            "Simplified Chinese and Chinese names must not be romanized"
        )
    return None


def _parse_json_response(raw: str, context: str = "") -> dict:
    """
    Parse JSON from LLM response.
    Strips markdown code fences if present.
    """
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate = text[start:end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

        logger.error("JSON parse error [%s]: %s\nRaw response:\n%s", context, e, text[:500])
        raise JSONParseError(str(e), text)


def _llm_metadata(response) -> dict:
    return {
        "provider": response.provider,
        "model": response.model,
        "model_id": getattr(response, "model_id", "") or "",
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
    }


class Summarizer:
    """
    Orchestrates the summarization pipeline.
    """

    def __init__(self, router: LLMRouter, state_manager: StateManager):
        self._router = router
        self._state = state_manager

    def _json_parse_max_attempts(self) -> int:
        retry_cfg = getattr(getattr(self._router, "_config", None), "retry", None)
        attempts = getattr(retry_cfg, "json_parse_max_attempts", 1)
        return max(1, int(attempts or 1))

    def _complete_and_parse_json(
        self,
        prompt: str,
        system: Optional[str],
        context: str,
        task: str,
        validate: Optional[Callable[[dict], Optional[str]]] = None,
    ) -> dict:
        max_attempts = self._json_parse_max_attempts()
        last_error: Optional[JSONParseError] = None
        last_raw = ""

        for attempt in range(1, max_attempts + 1):
            response = self._router.complete(
                prompt,
                system=system,
                context=context,
                task=task,
            )
            try:
                parsed = _parse_json_response(response.content, context=context)
                if validate:
                    validation_error = validate(parsed)
                    if validation_error:
                        raise JSONValidationError(
                            validation_error,
                            json.dumps(parsed, ensure_ascii=False),
                        )
                parsed["_llm"] = _llm_metadata(response)
                return parsed
            except JSONParseError as e:
                last_error = e
                last_raw = e.raw_text
                if graceful_stop_requested():
                    logger.error(
                        "JSON parse/validation failed for %s after graceful stop was "
                        "requested; aborting without retry.",
                        context,
                    )
                    break
                if attempt < max_attempts:
                    logger.warning(
                        "JSON parse/validation failed for %s on attempt %s/%s: %s; "
                        "retrying the original %s request.",
                        context,
                        attempt,
                        max_attempts,
                        e,
                        task,
                    )
                else:
                    logger.error(
                        "JSON parse/validation failed for %s after %s attempt(s).",
                        context,
                        max_attempts,
                    )

        error = str(last_error) if last_error else "unknown JSON parse error"
        raw_preview = last_raw[:2000]
        logger.error(
            "Fatal JSON parse failure [%s]: %s\nLast raw response:\n%s",
            context,
            error,
            raw_preview,
        )
        raise JSONParseError(
            (
                f"JSON output for {context} is invalid after "
                f"{max_attempts} attempt(s): {error}"
            ),
            last_raw,
        )

    def summarize_batch(
        self,
        batch_index: int,
        chunks: list[Chunk],
        overlap_context: Optional[dict] = None,
        save: bool = True,
        use_cache: bool = True,
    ) -> dict:
        """
        Summarize multiple raw chunks into one compact batch summary.
        Skips if already done by checkpoint.
        """
        if use_cache and self._state.is_batch_summary_done(batch_index):
            cached = self._state.load_batch_summary(batch_index)
            if (
                cached
                and not self._state.has_parse_error(cached)
                and not _chinese_output_error(cached)
            ):
                logger.info("Batch %s: already done, loading from cache.", batch_index)
                return cached
            logger.warning(
                "Batch %s: cached summary has parse/language error; regenerating.",
                batch_index,
            )
            self._state.unmark_batch_summary_done(batch_index)

        if not chunks:
            raise ValueError(f"Batch {batch_index} has no chunks to summarize.")

        chunk_indices = [chunk.index for chunk in chunks]
        logger.info(
            "Batch %s: summarizing raw chunks %s-%s.",
            batch_index,
            chunk_indices[0],
            chunk_indices[-1],
        )
        raw_chunks = [
            {
                "chunk_index": chunk.index,
                "chapter_hint": chunk.chapter_title or "",
                "text": chunk.text,
            }
            for chunk in chunks
        ]

        system, prompt = batch_summary_prompt(raw_chunks, batch_index, overlap_context)
        summary = self._complete_and_parse_json(
            prompt,
            system=system,
            context=f"batch_{batch_index}",
            task="batch_summary",
            validate=_chinese_output_error,
        )
        summary["batch_index"] = batch_index
        summary["chunk_range"] = {"start": chunk_indices[0], "end": chunk_indices[-1]}

        if save:
            self._state.save_batch_summary(batch_index, summary)
        return summary

    def update_story_state(
        self,
        batch_summaries: list[dict],
        state_update_index: Optional[int] = None,
        batch_range: Optional[tuple[int, int]] = None,
    ):
        """
        Merge multiple batch summaries into the global Story State via a delta.
        """
        bad_batches = [
            summary.get("batch_index")
            for summary in batch_summaries
            if self._state.has_parse_error(summary)
        ]
        if bad_batches:
            raise RuntimeError(
                f"Story State update cannot use invalid batch summaries: {bad_batches}"
            )
        non_chinese_batches = [
            summary.get("batch_index")
            for summary in batch_summaries
            if _chinese_output_error(summary)
        ]
        if non_chinese_batches:
            raise RuntimeError(
                "Story State update cannot use non-Chinese batch summaries: "
                f"{non_chinese_batches}. Regenerate these batch summaries first."
            )

        if (
            state_update_index is not None
            and self._state.is_state_update_done(state_update_index)
        ):
            cached = self._state.load_state_delta(state_update_index)
            if cached and not self._state.has_parse_error(cached):
                logger.info(
                    "State update %s: already done, skipping.",
                    state_update_index,
                )
                return self._state.story_state

        if batch_range is None:
            batch_indices = [
                summary.get("batch_index")
                for summary in batch_summaries
                if summary.get("batch_index") is not None
            ]
            batch_range = (
                min(batch_indices),
                max(batch_indices),
            ) if batch_indices else (None, None)

        state_update_input = {
            "schema_version": SCHEMA_VERSION,
            "state_update_index": state_update_index,
            "batch_range": {
                "start": batch_range[0],
                "end": batch_range[1],
            },
            "batch_summaries": batch_summaries,
        }

        state_context = self._state.build_story_state_context(state_update_input)
        system, prompt = story_state_delta_prompt(state_context, state_update_input)
        logger.info(
            "State update %s: built bounded state context (chars=%s, related_entities=%s).",
            state_update_index,
            len(json.dumps(state_context, ensure_ascii=False)),
            state_context.get("context_stats", {}).get("related_entity_count"),
        )
        delta = self._complete_and_parse_json(
            prompt,
            system=system,
            context=f"story_state_delta:{state_update_index}",
            task="state_delta",
            validate=_chinese_output_error,
        )
        if state_update_index is not None:
            delta["state_update_index"] = state_update_index
            delta["batch_range"] = {"start": batch_range[0], "end": batch_range[1]}
            self._state.save_state_delta(state_update_index, delta)
        self._state.apply_story_state_delta(delta)
        if state_update_index is not None:
            self._state.mark_state_update_done(state_update_index)
        logger.info("Story State updated from delta.")
        return self._state.story_state
