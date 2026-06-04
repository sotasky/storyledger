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
from storyledger.llm.router import LLMRouter
from storyledger.pipeline.chunker import Chunk
from storyledger.pipeline.state_manager import StateManager
from storyledger.prompts.templates import (
    chunk_summary_prompt,
    batch_summary_prompt,
    story_state_update_prompt,
)

logger = logging.getLogger(__name__)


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
        logger.error(f"JSON parse error [{context}]: {e}\nRaw response:\n{text[:500]}")
        # Return a minimal fallback rather than crashing
        return {"_parse_error": str(e), "_raw": text[:2000]}


class Summarizer:
    """
    Orchestrates the summarization pipeline.
    """

    def __init__(self, router: LLMRouter, state_manager: StateManager):
        self._router = router
        self._state = state_manager

    # ── Chunk Summary ─────────────────────────────────────────────────────────

    def summarize_chunk(self, chunk: Chunk) -> dict:
        """
        Summarize a single chunk. Returns parsed summary dict.
        Skips if already done (checkpoint).
        """
        if self._state.is_chunk_done(chunk.index):
            logger.info(f"  Chunk {chunk.index}: already done, loading from cache.")
            return self._state.load_chunk_summary(chunk.index)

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
        summary = _parse_json_response(response.content, context=f"chunk_{chunk.index}")

        self._state.save_chunk_summary(chunk.index, summary)
        return summary

    # ── Batch Summary ─────────────────────────────────────────────────────────

    def summarize_batch(self, batch_index: int, chunk_indices: list[int]) -> dict:
        """
        Merge chunk summaries for a batch into a batch summary.
        Skips if already done (checkpoint).
        """
        if self._state.is_batch_done(batch_index):
            logger.info(f"Batch {batch_index}: already done, loading from cache.")
            return self._state.load_batch_summary(batch_index)

        logger.info(
            f"Batch {batch_index}: merging chunks {chunk_indices[0]}–{chunk_indices[-1]}"
        )
        chunk_summaries = self._state.load_chunk_summaries(chunk_indices)
        system, prompt = batch_summary_prompt(chunk_summaries, batch_index)
        response = self._router.complete(prompt, system=system)
        summary = _parse_json_response(response.content, context=f"batch_{batch_index}")

        self._state.save_batch_summary(batch_index, summary)
        return summary

    # ── Story State Update ────────────────────────────────────────────────────

    def update_story_state(self, batch_summary: dict):
        """
        Merge a batch summary into the global Story State.
        """
        current_state = self._state.story_state
        system, prompt = story_state_update_prompt(current_state, batch_summary)
        response = self._router.complete(prompt, system=system)
        new_state = _parse_json_response(response.content, context="story_state_update")
        self._state.update_story_state(new_state)
        logger.info("Story State updated.")
