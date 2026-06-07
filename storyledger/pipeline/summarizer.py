from __future__ import annotations

"""
Summarizer for StoryLedger.

Handles:
- Per-chunk summarization (F5)
- Batch summarization of multiple chunk summaries (F6)
- Story State update from batch summary (F7)
"""

import json
import logging
import re
from typing import Optional
from storyledger.llm.router import LLMRouter, graceful_stop_requested
from storyledger.pipeline.chunker import Chunk
from storyledger.pipeline.state_manager import StateManager
from storyledger.prompts.templates import (
    chunk_summary_prompt,
    batch_summary_prompt,
    story_state_delta_prompt,
)

logger = logging.getLogger(__name__)


class JSONParseError(ValueError):
    def __init__(self, message: str, raw_text: str):
        super().__init__(message)
        self.raw_text = raw_text


def _parse_json_response(raw: str, context: str = "") -> dict:
    """
    Parse JSON from LLM response.
    Strips markdown code fences if present.
    """
    text = raw.strip()
    # Remove ```json ... ``` fences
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

        logger.error(f"JSON parse error [{context}]: {e}\nRaw response:\n{text[:500]}")
        raise JSONParseError(str(e), text)


def _json_repair_prompt(raw_text: str, error: str, context: str) -> tuple[str, str]:
    system = (
        "你是 JSON 修复器。只修复语法，使输入变成合法 JSON。"
        "不要补充事实，不要改写字段含义，不要输出 JSON 以外的内容。"
    )
    prompt = f"""下面是一次小说摘要任务返回的非法 JSON。
上下文：{context}
解析错误：{error}

请只修复 JSON 语法并输出完整合法 JSON。

<broken_json>
{raw_text}
</broken_json>
"""
    return system, prompt


class Summarizer:
    """
    Orchestrates the summarization pipeline.
    """

    def __init__(self, router: LLMRouter, state_manager: StateManager):
        self._router = router
        self._state = state_manager

    @staticmethod
    def _parse_error_summary(
        context: str,
        error: str,
        raw_text: str,
        repair_raw_text: str = "",
        fallback: Optional[dict] = None,
    ) -> dict:
        summary = dict(fallback or {})
        summary.update({
            "_parse_error": True,
            "_parse_context": context,
            "_parse_error_message": error,
            "_raw_response": raw_text,
        })
        if repair_raw_text:
            summary["_repair_raw_response"] = repair_raw_text
        return summary

    def _parse_or_repair(
        self,
        raw: str,
        context: str,
        fallback: Optional[dict] = None,
    ) -> dict:
        try:
            return _parse_json_response(raw, context=context)
        except JSONParseError as e:
            if graceful_stop_requested():
                logger.error(
                    f"JSON parse failed for {context} after graceful stop was "
                    "requested; saving parse-error record without starting repair."
                )
                return self._parse_error_summary(
                    context=context,
                    error=str(e),
                    raw_text=e.raw_text,
                    fallback=fallback,
                )
            logger.warning(f"Attempting JSON repair for {context}.")
            system, prompt = _json_repair_prompt(e.raw_text, str(e), context)
            try:
                response = self._router.complete(
                    prompt,
                    system=system,
                    context=f"{context}:repair",
                )
                return _parse_json_response(response.content, context=f"{context}:repair")
            except JSONParseError as repair_error:
                logger.error(
                    f"JSON repair failed for {context}; saving parse-error record "
                    "and continuing."
                )
                return self._parse_error_summary(
                    context=context,
                    error=str(repair_error),
                    raw_text=e.raw_text,
                    repair_raw_text=repair_error.raw_text,
                    fallback=fallback,
                )
            except Exception as repair_call_error:
                logger.error(
                    f"JSON repair request failed for {context}; saving parse-error "
                    "record and continuing: {repair_call_error}"
                )
                return self._parse_error_summary(
                    context=context,
                    error=str(repair_call_error),
                    raw_text=e.raw_text,
                    fallback=fallback,
                )

    def _previous_chunk_context(self, chunk_index: int) -> str:
        if chunk_index <= 0:
            return ""
        previous = self._state.load_chunk_summary(chunk_index - 1)
        if not previous or self._state.has_parse_error(previous):
            return ""
        compact = {
            "chunk_index": previous.get("chunk_index", chunk_index - 1),
            "chapter_hint": previous.get("chapter_hint", ""),
            "plot_points": previous.get("plot_points", [])[-5:],
            "events": previous.get("events", [])[-5:],
            "characters": previous.get("characters", [])[-12:],
            "entities": previous.get("entities", [])[-20:],
            "foreshadowing": previous.get("foreshadowing", [])[-10:],
        }
        text = json.dumps(compact, ensure_ascii=False)
        return text[:3000]

    # ── Chunk Summary ─────────────────────────────────────────────────────────

    def summarize_chunk(self, chunk: Chunk) -> dict:
        """
        Summarize a single chunk. Returns parsed summary dict.
        Skips if already done (checkpoint).
        """
        if self._state.is_chunk_done(chunk.index):
            cached = self._state.load_chunk_summary(chunk.index)
            if cached and not self._state.has_parse_error(cached):
                logger.info(f"  Chunk {chunk.index}: already done, loading from cache.")
                return cached
            logger.warning(
                f"  Chunk {chunk.index}: cached summary has parse error; regenerating."
            )
            self._state.unmark_chunk_done(chunk.index)

        logger.info(
            f"  Chunk {chunk.index}: summarizing "
            f"(~{chunk.token_count} tokens, chapter={chunk.chapter_title or 'N/A'})"
        )
        system, prompt = chunk_summary_prompt(
            chunk_text=chunk.text,
            chunk_index=chunk.index,
            chapter_hint=chunk.chapter_title or "",
            previous_context=self._previous_chunk_context(chunk.index),
        )
        response = self._router.complete(
            prompt,
            system=system,
            context=f"chunk_{chunk.index}",
        )
        summary = self._parse_or_repair(
            response.content,
            context=f"chunk_{chunk.index}",
            fallback={
                "schema_version": 2,
                "chunk_index": chunk.index,
                "chapter_hint": chunk.chapter_title or "",
            },
        )

        if self._state.has_parse_error(summary):
            logger.error(
                f"  Chunk {chunk.index}: summary JSON invalid after repair; "
                "saved error record but not marked done."
            )
        self._state.save_chunk_summary(
            chunk.index,
            summary,
            mark_done=not self._state.has_parse_error(summary),
        )
        return summary

    # ── Batch Summary ─────────────────────────────────────────────────────────

    def summarize_batch(self, batch_index: int, chunk_indices: list[int]) -> dict:
        """
        Merge chunk summaries for a batch into a batch summary.
        Skips if already done (checkpoint).
        """
        if self._state.is_batch_summary_done(batch_index):
            cached = self._state.load_batch_summary(batch_index)
            if cached and not self._state.has_parse_error(cached):
                logger.info(f"Batch {batch_index}: already done, loading from cache.")
                return cached
            logger.warning(
                f"Batch {batch_index}: cached summary has parse error; regenerating."
            )
            self._state.unmark_batch_summary_done(batch_index)

        logger.info(
            f"Batch {batch_index}: merging chunks {chunk_indices[0]}–{chunk_indices[-1]}"
        )
        chunk_summaries = self._state.load_chunk_summaries(chunk_indices)
        bad_chunks = [
            s.get("chunk_index")
            for s in chunk_summaries
            if self._state.has_parse_error(s)
        ]
        if bad_chunks or len(chunk_summaries) != len(chunk_indices):
            missing = sorted(
                set(chunk_indices) - {
                    s.get("chunk_index")
                    for s in chunk_summaries
                    if s.get("chunk_index") is not None
                }
            )
            summary = {
                "schema_version": 2,
                "batch_index": batch_index,
                "chunk_range": {
                    "start": chunk_indices[0] if chunk_indices else None,
                    "end": chunk_indices[-1] if chunk_indices else None,
                },
                "_parse_error": True,
                "_parse_context": f"batch_{batch_index}:input_chunks",
                "_parse_error_message": (
                    f"Cannot build batch summary; bad_chunks={bad_chunks}, "
                    f"missing_chunks={missing}"
                ),
            }
            self._state.save_batch_summary(batch_index, summary)
            logger.error(
                f"Batch {batch_index}: skipped because chunk summaries are invalid "
                f"or missing. bad_chunks={bad_chunks}, missing_chunks={missing}"
            )
            return summary

        system, prompt = batch_summary_prompt(chunk_summaries, batch_index)
        response = self._router.complete(
            prompt,
            system=system,
            context=f"batch_{batch_index}",
        )
        summary = self._parse_or_repair(
            response.content,
            context=f"batch_{batch_index}",
            fallback={
                "schema_version": 2,
                "batch_index": batch_index,
                "chunk_range": {
                    "start": chunk_indices[0] if chunk_indices else None,
                    "end": chunk_indices[-1] if chunk_indices else None,
                },
            },
        )

        self._state.save_batch_summary(batch_index, summary)
        if self._state.has_parse_error(summary):
            logger.error(
                f"Batch {batch_index}: summary JSON invalid after repair; "
                "saved error record but not marked done."
            )
        return summary

    # ── Story State Update ────────────────────────────────────────────────────

    def update_story_state(self, batch_summary: dict, batch_index: Optional[int] = None):
        """
        Merge a batch summary into the global Story State via a deterministic delta.
        """
        if self._state.has_parse_error(batch_summary):
            logger.error("Story State update skipped because batch summary is invalid.")
            return self._state.story_state

        if batch_index is not None and self._state.is_state_update_done(batch_index):
            cached = self._state.load_state_delta(batch_index)
            if cached and not self._state.has_parse_error(cached):
                logger.info(f"State update {batch_index}: already done, skipping.")
                return self._state.story_state

        current_state = self._state.story_state
        system, prompt = story_state_delta_prompt(current_state, batch_summary)
        response = self._router.complete(
            prompt,
            system=system,
            context=f"story_state_delta:{batch_index}",
        )
        delta = self._parse_or_repair(
            response.content,
            context="story_state_delta",
            fallback={
                "schema_version": 2,
                "batch_index": batch_index,
            },
        )
        if batch_index is not None:
            delta.setdefault("batch_index", batch_index)
            self._state.save_state_delta(batch_index, delta)
        if self._state.has_parse_error(delta):
            logger.error(
                f"State update {batch_index}: delta JSON invalid after repair; "
                "saved error record but not applied."
            )
            return self._state.story_state
        self._state.apply_story_state_delta(delta)
        if batch_index is not None:
            self._state.mark_state_update_done(batch_index)
        logger.info("Story State updated from delta.")
        return self._state.story_state
