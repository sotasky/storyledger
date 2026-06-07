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
                return _parse_json_response(response.content, context=context)
            except JSONParseError as e:
                last_error = e
                last_raw = e.raw_text
                if graceful_stop_requested():
                    logger.error(
                        "JSON parse failed for %s after graceful stop was "
                        "requested; aborting without retry.",
                        context,
                    )
                    break
                if attempt < max_attempts:
                    logger.warning(
                        "JSON parse failed for %s on attempt %s/%s; retrying "
                        "the original %s request.",
                        context,
                        attempt,
                        max_attempts,
                        task,
                    )
                else:
                    logger.error(
                        "JSON parse failed for %s after %s attempt(s).",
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
        summary = self._complete_and_parse_json(
            prompt,
            system=system,
            context=f"chunk_{chunk.index}",
            task="chunk_summary",
        )
        self._state.save_chunk_summary(
            chunk.index,
            summary,
            mark_done=True,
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
            raise RuntimeError(
                f"Cannot build batch {batch_index} summary; "
                f"bad_chunks={bad_chunks}, missing_chunks={missing}"
            )

        system, prompt = batch_summary_prompt(chunk_summaries, batch_index)
        summary = self._complete_and_parse_json(
            prompt,
            system=system,
            context=f"batch_{batch_index}",
            task="batch_summary",
        )

        self._state.save_batch_summary(batch_index, summary)
        return summary

    # ── Story State Update ────────────────────────────────────────────────────

    def update_story_state(self, batch_summary: dict, batch_index: Optional[int] = None):
        """
        Merge a batch summary into the global Story State via a deterministic delta.
        """
        if self._state.has_parse_error(batch_summary):
            raise RuntimeError("Story State update cannot use an invalid batch summary.")

        if batch_index is not None and self._state.is_state_update_done(batch_index):
            cached = self._state.load_state_delta(batch_index)
            if cached and not self._state.has_parse_error(cached):
                logger.info(f"State update {batch_index}: already done, skipping.")
                return self._state.story_state

        state_context = self._state.build_story_state_context(batch_summary)
        system, prompt = story_state_delta_prompt(state_context, batch_summary)
        logger.info(
            "State update %s: built bounded state context "
            "(chars=%s, related_entities=%s).",
            batch_index,
            len(json.dumps(state_context, ensure_ascii=False)),
            state_context.get("context_stats", {}).get("related_entity_count"),
        )
        delta = self._complete_and_parse_json(
            prompt,
            system=system,
            context=f"story_state_delta:{batch_index}",
            task="state_delta",
        )
        if batch_index is not None:
            delta.setdefault("batch_index", batch_index)
            self._state.save_state_delta(batch_index, delta)
        self._state.apply_story_state_delta(delta)
        if batch_index is not None:
            self._state.mark_state_update_done(batch_index)
        logger.info("Story State updated from delta.")
        return self._state.story_state
