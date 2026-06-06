from __future__ import annotations

"""
State Manager for StoryLedger.

Responsibilities:
- Maintain the global Story State (8 categories)
- Persist all intermediate results (chunk summaries, batch summaries, story state)
- Checkpoint tracking: which chunks/batches have been processed
- Resume support: skip already-processed chunks on restart
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ── Empty Story State ─────────────────────────────────────────────────────────

def empty_story_state() -> dict:
    return {
        "main_plot": "",
        "timeline": [],
        "characters": {},
        "character_relations": [],
        "factions": {},
        "worldbuilding": {
            "rules": [],
            "locations": [],
            "items": [],
            "other": [],
        },
        "foreshadowing": {
            "open": [],
            "resolved": [],
        },
        "filler_log": [],
    }


# ── Progress Checkpoint ───────────────────────────────────────────────────────

@dataclass
class ProgressCheckpoint:
    total_chunks: int = 0
    processed_chunks: list[int] = field(default_factory=list)  # chunk indices done
    processed_batch_summaries: list[int] = field(default_factory=list)
    processed_state_updates: list[int] = field(default_factory=list)


# ── State Manager ─────────────────────────────────────────────────────────────

class StateManager:
    """
    Manages all persistent state for a StoryLedger run.

    Directory layout under progress_dir/:
      checkpoint.json          — which chunks/batches are done
      story_state.json         — current global Story State
      chunks/chunk_{i}.json    — per-chunk summaries
      batches/batch_{i}.json   — per-batch summaries
    """

    def __init__(self, progress_dir: str):
        self._dir = Path(progress_dir)
        self._chunks_dir = self._dir / "chunks"
        self._batches_dir = self._dir / "batches"
        self._checkpoint_path = self._dir / "checkpoint.json"
        self._state_path = self._dir / "story_state.json"

        self._dir.mkdir(parents=True, exist_ok=True)
        self._chunks_dir.mkdir(exist_ok=True)
        self._batches_dir.mkdir(exist_ok=True)

        self._checkpoint = self._load_checkpoint()
        self._story_state = self._load_story_state()

    # ── Checkpoint ────────────────────────────────────────────────────────────

    def _load_checkpoint(self) -> ProgressCheckpoint:
        if self._checkpoint_path.exists():
            data = self._read_json(self._checkpoint_path)
            cp = ProgressCheckpoint(
                total_chunks=data.get("total_chunks", 0),
                processed_chunks=data.get("processed_chunks", []),
                processed_batch_summaries=data.get(
                    "processed_batch_summaries",
                    data.get("processed_batches", []),
                ),
                processed_state_updates=data.get("processed_state_updates", []),
            )
            logger.info(
                f"Resuming: {len(cp.processed_chunks)}/{cp.total_chunks} chunks done, "
                f"{len(cp.processed_batch_summaries)} batch summaries done, "
                f"{len(cp.processed_state_updates)} state updates done."
            )
            return cp
        return ProgressCheckpoint()

    def _save_checkpoint(self):
        self._write_json(self._checkpoint_path, asdict(self._checkpoint))

    def set_total_chunks(self, n: int):
        self._checkpoint.total_chunks = n
        self._save_checkpoint()

    def is_chunk_done(self, chunk_index: int) -> bool:
        return chunk_index in self._checkpoint.processed_chunks

    def is_batch_summary_done(self, batch_index: int) -> bool:
        return batch_index in self._checkpoint.processed_batch_summaries

    def is_state_update_done(self, batch_index: int) -> bool:
        return batch_index in self._checkpoint.processed_state_updates

    def is_batch_done(self, batch_index: int) -> bool:
        """Backward-compatible alias for completed batch summaries."""
        return self.is_batch_summary_done(batch_index)

    def mark_chunk_done(self, chunk_index: int):
        if chunk_index not in self._checkpoint.processed_chunks:
            self._checkpoint.processed_chunks.append(chunk_index)
            self._save_checkpoint()

    def unmark_chunk_done(self, chunk_index: int):
        if chunk_index in self._checkpoint.processed_chunks:
            self._checkpoint.processed_chunks.remove(chunk_index)
            self._save_checkpoint()

    def mark_batch_summary_done(self, batch_index: int):
        if batch_index not in self._checkpoint.processed_batch_summaries:
            self._checkpoint.processed_batch_summaries.append(batch_index)
            self._save_checkpoint()

    def unmark_batch_summary_done(self, batch_index: int):
        if batch_index in self._checkpoint.processed_batch_summaries:
            self._checkpoint.processed_batch_summaries.remove(batch_index)
            self._save_checkpoint()

    def mark_state_update_done(self, batch_index: int):
        if batch_index not in self._checkpoint.processed_state_updates:
            self._checkpoint.processed_state_updates.append(batch_index)
            self._save_checkpoint()

    def mark_batch_done(self, batch_index: int):
        """Backward-compatible alias for completed batch summaries."""
        self.mark_batch_summary_done(batch_index)

    # ── Story State ───────────────────────────────────────────────────────────

    def _load_story_state(self) -> dict:
        if self._state_path.exists():
            return self._read_json(self._state_path)
        return empty_story_state()

    @property
    def story_state(self) -> dict:
        return self._story_state

    def update_story_state(self, new_state: dict):
        self._story_state = new_state
        self._write_json(self._state_path, new_state)
        logger.debug("Story state saved.")

    @staticmethod
    def has_parse_error(summary: Optional[dict]) -> bool:
        return bool(summary and summary.get("_parse_error"))

    # ── Chunk Summaries ───────────────────────────────────────────────────────

    def save_chunk_summary(self, chunk_index: int, summary: dict):
        path = self._chunks_dir / f"chunk_{chunk_index:05d}.json"
        self._write_json(path, summary)
        self.mark_chunk_done(chunk_index)
        logger.debug(f"Chunk {chunk_index} summary saved.")

    def load_chunk_summary(self, chunk_index: int) -> Optional[dict]:
        path = self._chunks_dir / f"chunk_{chunk_index:05d}.json"
        if path.exists():
            return self._read_json(path)
        return None

    def load_chunk_summaries(self, chunk_indices: list[int]) -> list[dict]:
        """Load summaries for a list of chunk indices (for batch assembly)."""
        summaries = []
        for i in chunk_indices:
            s = self.load_chunk_summary(i)
            if s:
                summaries.append(s)
            else:
                logger.warning(f"Missing chunk summary for index {i}")
        return summaries

    # ── Batch Summaries ───────────────────────────────────────────────────────

    def save_batch_summary(self, batch_index: int, summary: dict):
        """Save batch summary to disk. Does NOT mark the summary as done."""
        path = self._batches_dir / f"batch_{batch_index:04d}.json"
        self._write_json(path, summary)
        logger.debug(f"Batch {batch_index} summary saved.")

    def load_batch_summary(self, batch_index: int) -> Optional[dict]:
        path = self._batches_dir / f"batch_{batch_index:04d}.json"
        if path.exists():
            return self._read_json(path)
        return None

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _read_json(path: Path) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _write_json(path: Path, data: dict):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
