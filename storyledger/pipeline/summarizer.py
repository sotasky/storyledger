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
from storyledger.llm.router import LLMRouter
from storyledger.pipeline.chunker import Chunk
from storyledger.pipeline.state_manager import StateManager
from storyledger.prompts.templates import (
    chunk_summary_prompt,
    batch_summary_prompt,
    story_state_update_prompt,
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

    def _parse_or_repair(self, raw: str, context: str) -> dict:
        try:
            return _parse_json_response(raw, context=context)
        except JSONParseError as e:
            logger.warning(f"Attempting JSON repair for {context}.")
            system, prompt = _json_repair_prompt(e.raw_text, str(e), context)
            response = self._router.complete(prompt, system=system)
            return _parse_json_response(response.content, context=f"{context}:repair")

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
        )
        response = self._router.complete(prompt, system=system)
        summary = self._parse_or_repair(response.content, context=f"chunk_{chunk.index}")

        self._state.save_chunk_summary(chunk.index, summary)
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
        system, prompt = batch_summary_prompt(chunk_summaries, batch_index)
        response = self._router.complete(prompt, system=system)
        summary = self._parse_or_repair(response.content, context=f"batch_{batch_index}")

        self._state.save_batch_summary(batch_index, summary)
        return summary

    # ── Story State Update ────────────────────────────────────────────────────

    def update_story_state(self, batch_summary: dict, batch_index: Optional[int] = None):
        """
        Merge a batch summary into the global Story State.
        """
        current_state = self._state.story_state
        system, prompt = story_state_update_prompt(current_state, batch_summary)
        response = self._router.complete(prompt, system=system)
        new_state = self._parse_or_repair(response.content, context="story_state_update")
        self._state.update_story_state(new_state)
        if batch_index is not None:
            self._state.mark_state_update_done(batch_index)
        logger.info("Story State updated.")
