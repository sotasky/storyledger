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
import re
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from storyledger.schema import SCHEMA_VERSION

logger = logging.getLogger(__name__)


def _safe_path_part(value: str, fallback: str) -> str:
    value = value.strip()
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    value = value.rstrip(" .")
    return value or fallback


def progress_dir_for_input(progress_root: str, input_file: str) -> Path:
    """
    Derive an isolated progress directory for one input file.

    Example:
      progress_dir_for_input(".progress", "story_storage/雪中悍刀行.txt")
      -> .progress/雪中悍刀行/txt
    """
    input_path = Path(input_file)
    name = _safe_path_part(input_path.stem, "untitled")
    ext = _safe_path_part(input_path.suffix.lstrip(".").lower(), "no_ext")
    return Path(progress_root) / name / ext


# ── Empty Story State ─────────────────────────────────────────────────────────

def _ensure_dir(path: Path, **kwargs):
    start = time.perf_counter()
    logger.debug("Disk mkdir start | path=%s", path)
    try:
        path.mkdir(**kwargs)
    except Exception:
        logger.debug(
            "Disk mkdir failed | path=%s elapsed=%.3fs",
            path,
            time.perf_counter() - start,
            exc_info=True,
        )
        raise
    logger.debug(
        "Disk mkdir end | path=%s elapsed=%.3fs",
        path,
        time.perf_counter() - start,
    )


def empty_story_state() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "main_plot": "",
        "timeline": [],
        "characters": {},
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
        self._batch_dry_run_one_dir = self._dir / "batch_dry_run_one"
        self._state_deltas_dir = self._dir / "state_deltas"
        self._checkpoint_path = self._dir / "checkpoint.json"
        self._state_path = self._dir / "story_state.json"
        self._checkpoint_lock = threading.RLock()

        _ensure_dir(self._dir, parents=True, exist_ok=True)
        _ensure_dir(self._chunks_dir, exist_ok=True)
        _ensure_dir(self._batches_dir, exist_ok=True)
        _ensure_dir(self._state_deltas_dir, exist_ok=True)

        self._checkpoint = self._load_checkpoint()
        self._story_state = self._load_story_state()

    # ── Checkpoint ────────────────────────────────────────────────────────────

    def _load_checkpoint(self) -> ProgressCheckpoint:
        if self._checkpoint_path.exists():
            data = self._read_json(self._checkpoint_path)
            cp = ProgressCheckpoint(
                total_chunks=data.get("total_chunks", 0),
                processed_chunks=data.get("processed_chunks", []),
                processed_batch_summaries=data.get("processed_batch_summaries", []),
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
        with self._checkpoint_lock:
            self._write_json(self._checkpoint_path, asdict(self._checkpoint))

    def set_total_chunks(self, n: int):
        with self._checkpoint_lock:
            self._checkpoint.total_chunks = n
            self._save_checkpoint()

    def is_chunk_done(self, chunk_index: int) -> bool:
        with self._checkpoint_lock:
            return chunk_index in self._checkpoint.processed_chunks

    def is_batch_summary_done(self, batch_index: int) -> bool:
        with self._checkpoint_lock:
            return batch_index in self._checkpoint.processed_batch_summaries

    def is_state_update_done(self, batch_index: int) -> bool:
        with self._checkpoint_lock:
            return batch_index in self._checkpoint.processed_state_updates

    @property
    def processed_chunk_indices(self) -> set[int]:
        with self._checkpoint_lock:
            return set(self._checkpoint.processed_chunks)

    @property
    def processed_batch_summary_indices(self) -> set[int]:
        with self._checkpoint_lock:
            return set(self._checkpoint.processed_batch_summaries)

    @property
    def processed_state_update_indices(self) -> set[int]:
        with self._checkpoint_lock:
            return set(self._checkpoint.processed_state_updates)

    def mark_chunk_done(self, chunk_index: int):
        with self._checkpoint_lock:
            if chunk_index not in self._checkpoint.processed_chunks:
                self._checkpoint.processed_chunks.append(chunk_index)
                self._save_checkpoint()

    def mark_chunks_done(self, chunk_indices: list[int]):
        with self._checkpoint_lock:
            changed = False
            for chunk_index in chunk_indices:
                if chunk_index not in self._checkpoint.processed_chunks:
                    self._checkpoint.processed_chunks.append(chunk_index)
                    changed = True
            if changed:
                self._save_checkpoint()

    def unmark_chunk_done(self, chunk_index: int):
        with self._checkpoint_lock:
            if chunk_index in self._checkpoint.processed_chunks:
                self._checkpoint.processed_chunks.remove(chunk_index)
                self._save_checkpoint()

    def mark_batch_summary_done(self, batch_index: int):
        with self._checkpoint_lock:
            if batch_index not in self._checkpoint.processed_batch_summaries:
                self._checkpoint.processed_batch_summaries.append(batch_index)
                self._save_checkpoint()

    def unmark_batch_summary_done(self, batch_index: int):
        with self._checkpoint_lock:
            if batch_index in self._checkpoint.processed_batch_summaries:
                self._checkpoint.processed_batch_summaries.remove(batch_index)
                self._save_checkpoint()

    def mark_state_update_done(self, batch_index: int):
        with self._checkpoint_lock:
            if batch_index not in self._checkpoint.processed_state_updates:
                self._checkpoint.processed_state_updates.append(batch_index)
                self._save_checkpoint()

    # ── Story State ───────────────────────────────────────────────────────────

    def _load_story_state(self) -> dict:
        if self._state_path.exists():
            return self._normalize_story_state(self._read_json(self._state_path))
        return empty_story_state()

    @property
    def story_state(self) -> dict:
        return self._story_state

    def update_story_state(self, new_state: dict):
        self._story_state = new_state
        self._write_json(self._state_path, new_state)
        logger.debug("Story state saved.")

    def save_state_delta(self, batch_index: int, delta: dict):
        path = self._state_deltas_dir / f"delta_{batch_index:04d}.json"
        self._write_json(path, delta)
        logger.debug(f"State delta {batch_index} saved.")

    def load_state_delta(self, batch_index: int) -> Optional[dict]:
        path = self._state_deltas_dir / f"delta_{batch_index:04d}.json"
        if path.exists():
            return self._read_json(path)
        return None

    def first_missing_state_update_before(self, batch_index: int) -> Optional[int]:
        with self._checkpoint_lock:
            done = set(self._checkpoint.processed_state_updates)
        for i in range(batch_index):
            if i not in done:
                return i
        return None

    def next_batch_index(self) -> int:
        with self._checkpoint_lock:
            indices = set(self._checkpoint.processed_batch_summaries)
        indices.update(
            index
            for path in self._batches_dir.glob("batch_*.json")
            if (index := self._index_from_filename(path)) is not None
        )
        return max(indices) + 1 if indices else 0

    def next_state_update_index(self) -> int:
        with self._checkpoint_lock:
            indices = set(self._checkpoint.processed_state_updates)
        indices.update(
            index
            for path in self._state_deltas_dir.glob("delta_*.json")
            if (index := self._index_from_filename(path)) is not None
        )
        return max(indices) + 1 if indices else 0

    @staticmethod
    def _indices_from_range(value: object) -> set[int]:
        if not isinstance(value, dict):
            return set()
        start = value.get("start")
        end = value.get("end")
        if not isinstance(start, int) or not isinstance(end, int) or end < start:
            return set()
        return set(range(start, end + 1))

    def batch_chunk_indices(self, batch_index: int) -> set[int]:
        summary = self.load_batch_summary(batch_index)
        if not isinstance(summary, dict):
            return set()
        return self._indices_from_range(summary.get("chunk_range"))

    def state_delta_batch_indices(self, state_update_index: int) -> set[int]:
        delta = self.load_state_delta(state_update_index)
        if not isinstance(delta, dict) or self.has_parse_error(delta):
            return set()
        return self._indices_from_range(delta.get("batch_range"))

    def merged_batch_indices(self) -> set[int]:
        merged: set[int] = set()
        with self._checkpoint_lock:
            state_update_indices = sorted(self._checkpoint.processed_state_updates)
        for index in state_update_indices:
            merged.update(self.state_delta_batch_indices(index))
        return merged

    def pending_batch_indices_for_state_update(self) -> list[int]:
        merged = self.merged_batch_indices()
        with self._checkpoint_lock:
            processed_batch_summaries = set(self._checkpoint.processed_batch_summaries)

        next_index = 0
        while next_index in merged:
            next_index += 1

        pending = []
        while (
            next_index in processed_batch_summaries
            and next_index not in merged
        ):
            pending.append(next_index)
            next_index += 1
        return pending

    def build_story_state_context(self, batch_summary: dict) -> dict:
        state = self._story_state or empty_story_state()
        related = self._extract_batch_entities(batch_summary)

        recent_timeline = self._recent_items(state.get("timeline", []), limit=30)
        relevant_timeline = self._filter_items_by_entities(
            state.get("timeline", []),
            related,
            limit=20,
        )

        context = {
            "schema_version": state.get("schema_version", SCHEMA_VERSION),
            "context_kind": "bounded_story_state_context",
            "batch_index": batch_summary.get("batch_index") if isinstance(batch_summary, dict) else None,
            "state_update_index": batch_summary.get("state_update_index") if isinstance(batch_summary, dict) else None,
            "batch_range": batch_summary.get("batch_range") if isinstance(batch_summary, dict) else None,
            "global_brief": self._tail_text(state.get("main_plot", ""), 4000),
            "recent_timeline": self._dedupe_items(relevant_timeline + recent_timeline),
            "relevant_characters": self._relevant_characters(state, related),
            "active_foreshadowing": self._recent_items(
                state.get("foreshadowing", {}).get("open", [])
                if isinstance(state.get("foreshadowing"), dict)
                else [],
                limit=50,
            ),
            "recent_resolved_foreshadowing": self._recent_items(
                state.get("foreshadowing", {}).get("resolved", [])
                if isinstance(state.get("foreshadowing"), dict)
                else [],
                limit=20,
            ),
            "recent_filler_log": self._recent_items(state.get("filler_log", []), limit=20),
            "context_stats": {
                "related_entity_count": len(related),
                "total_timeline_count": len(state.get("timeline", []))
                if isinstance(state.get("timeline"), list)
                else 0,
                "total_character_count": len(state.get("characters", {}))
                if isinstance(state.get("characters"), dict)
                else 0,
            },
        }
        return context

    def apply_story_state_delta(self, delta: dict) -> dict:
        state = self._normalize_story_state(self._story_state or empty_story_state())
        state.setdefault("schema_version", SCHEMA_VERSION)
        state.setdefault("main_plot", "")
        state.setdefault("timeline", [])
        state.setdefault("characters", {})
        state.setdefault("foreshadowing", {"open": [], "resolved": []})
        state.setdefault("filler_log", [])

        self._append_main_plot(state, delta.get("main_plot_append", ""))
        self._append_unique_items(state["timeline"], delta.get("timeline_append", []))
        self._upsert_characters(state, delta.get("upsert_characters", {}))
        self._append_unique_items(
            state["foreshadowing"].setdefault("open", []),
            delta.get("foreshadowing_open_append", []),
        )
        self._resolve_foreshadowing(state, delta.get("foreshadowing_resolve", []))
        self._append_unique_items(state["filler_log"], delta.get("filler_log_append", []))

        self.update_story_state(state)
        return state

    @classmethod
    def _normalize_story_state(cls, state: dict) -> dict:
        if not isinstance(state, dict):
            return empty_story_state()

        foreshadowing = state.get("foreshadowing", {})
        if not isinstance(foreshadowing, dict):
            foreshadowing = {}

        return {
            "schema_version": SCHEMA_VERSION,
            "main_plot": str(state.get("main_plot") or ""),
            "timeline": state.get("timeline", []) if isinstance(state.get("timeline"), list) else [],
            "characters": cls._normalize_characters(state.get("characters", {})),
            "foreshadowing": {
                "open": foreshadowing.get("open", [])
                if isinstance(foreshadowing.get("open", []), list)
                else [],
                "resolved": foreshadowing.get("resolved", [])
                if isinstance(foreshadowing.get("resolved", []), list)
                else [],
            },
            "filler_log": state.get("filler_log", [])
            if isinstance(state.get("filler_log"), list)
            else [],
        }

    @staticmethod
    def _normalize_characters(value: object) -> dict:
        if not isinstance(value, dict):
            return {}
        result = {}
        for name, info in value.items():
            name = str(name).strip()
            if not name:
                continue
            info = info if isinstance(info, dict) else {}
            result[name] = {
                "status": str(info.get("status") or "").strip(),
                "development": str(info.get("development") or "").strip(),
            }
        return result

    @staticmethod
    def has_parse_error(summary: Optional[dict]) -> bool:
        return bool(summary and summary.get("_parse_error"))

    @staticmethod
    def _canonical_key(value: object) -> str:
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        return str(value).strip()

    @classmethod
    def _dedupe_items(cls, items: list) -> list:
        result = []
        seen = set()
        for item in items:
            key = cls._canonical_key(item)
            if key and key not in seen:
                result.append(item)
                seen.add(key)
        return result

    @staticmethod
    def _tail_text(value: object, max_chars: int) -> str:
        text = str(value or "").strip()
        if len(text) <= max_chars:
            return text
        return text[-max_chars:]

    @staticmethod
    def _recent_items(items: object, limit: int) -> list:
        if not isinstance(items, list):
            return []
        if limit <= 0:
            return []
        return items[-limit:]

    @staticmethod
    def _strings_from(value: object) -> list[str]:
        if isinstance(value, str):
            text = value.strip()
            return [text] if text else []
        if isinstance(value, list):
            result = []
            for item in value:
                result.extend(StateManager._strings_from(item))
            return result
        return []

    @classmethod
    def _extract_batch_entities(cls, batch_summary: dict) -> set[str]:
        if not isinstance(batch_summary, dict):
            return set()

        related: set[str] = set()

        for item in batch_summary.get("batch_summaries", []) or []:
            related.update(cls._extract_batch_entities(item))

        for event in batch_summary.get("key_events", []) or []:
            if isinstance(event, dict):
                related.update(cls._strings_from(event.get("characters", [])))

        for char in batch_summary.get("character_state_changes", []) or []:
            if isinstance(char, dict):
                related.update(cls._strings_from(char.get("name", "")))

        for thread_key in ("open_threads", "resolved_threads"):
            for thread in batch_summary.get(thread_key, []) or []:
                related.update(cls._strings_from(thread))

        return {name for name in related if name}

    @classmethod
    def _item_mentions_entities(cls, item: object, names: set[str]) -> bool:
        if not names:
            return False
        text = cls._canonical_key(item)
        return any(name and name in text for name in names)

    @classmethod
    def _filter_items_by_entities(cls, items: object, names: set[str], limit: int) -> list:
        if not isinstance(items, list) or not names:
            return []
        matches = [item for item in items if cls._item_mentions_entities(item, names)]
        return matches[-limit:] if limit > 0 else []

    @classmethod
    def _relevant_characters(cls, state: dict, related: set[str]) -> dict:
        characters = state.get("characters", {})
        if not isinstance(characters, dict) or not related:
            return {}

        result = {}
        for name, info in characters.items():
            info = info if isinstance(info, dict) else {}
            if name not in related:
                continue
            result[name] = {
                "status": cls._tail_text(info.get("status", ""), 800),
                "recent_development": cls._tail_text(info.get("development", ""), 1200),
            }
        return result

    @classmethod
    def _append_unique_items(cls, target: list, items: object):
        if not isinstance(items, list):
            items = [items] if items else []
        seen = {cls._canonical_key(item) for item in target}
        for item in items:
            key = cls._canonical_key(item)
            if key and key not in seen:
                target.append(item)
                seen.add(key)

    @staticmethod
    def _append_main_plot(state: dict, text: object):
        text = str(text or "").strip()
        if not text:
            return
        current = str(state.get("main_plot") or "").strip()
        if text in current:
            return
        state["main_plot"] = f"{current}\n\n{text}".strip() if current else text

    @staticmethod
    def _append_text_field(target: dict, field: str, value: object):
        value = str(value or "").strip()
        if not value:
            return
        current = str(target.get(field) or "").strip()
        if not current:
            target[field] = value
        elif value not in current:
            target[field] = f"{current}\n\n{value}"

    @classmethod
    def _upsert_characters(cls, state: dict, updates: object):
        if not isinstance(updates, dict):
            return
        characters = state.setdefault("characters", {})
        for name, info in updates.items():
            if not isinstance(info, dict):
                continue
            name = str(name).strip()
            if not name:
                continue
            current = characters.setdefault(name, {
                "status": "",
                "development": "",
            })
            value = str(info.get("status") or "").strip()
            if value:
                current["status"] = value
            cls._append_text_field(current, "development", info.get("development", ""))

    @classmethod
    def _resolve_foreshadowing(cls, state: dict, resolutions: object):
        if not isinstance(resolutions, list):
            return
        fs = state.setdefault("foreshadowing", {"open": [], "resolved": []})
        open_items = fs.setdefault("open", [])
        resolved = fs.setdefault("resolved", [])
        for item in resolutions:
            if isinstance(item, dict):
                match = str(item.get("match") or "").strip()
                resolution = str(item.get("resolution") or "").strip()
            else:
                match = str(item).strip()
                resolution = match
            if not resolution:
                continue
            if match:
                open_items[:] = [
                    old for old in open_items
                    if match not in cls._canonical_key(old)
                ]
            cls._append_unique_items(resolved, [resolution])

    # ── Chunk Summaries ───────────────────────────────────────────────────────

    def save_chunk_summary(self, chunk_index: int, summary: dict, mark_done: bool = True):
        path = self._chunks_dir / f"chunk_{chunk_index:05d}.json"
        self._write_json(path, summary)
        if mark_done:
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

    def save_batch_dry_run_one(self, batch_index: int, summary: dict) -> Path:
        """Save one preview batch summary without touching real batch progress."""
        _ensure_dir(self._batch_dry_run_one_dir, exist_ok=True)
        path = self._batch_dry_run_one_dir / f"batch_{batch_index:04d}.json"
        self._write_json(path, summary)
        logger.info("Dry-run batch %s summary saved: %s", batch_index, path)
        return path

    def load_batch_summary(self, batch_index: int) -> Optional[dict]:
        path = self._batches_dir / f"batch_{batch_index:04d}.json"
        if path.exists():
            return self._read_json(path)
        return None

    def load_batch_summaries(self, batch_indices: list[int]) -> list[dict]:
        summaries = []
        for index in batch_indices:
            summary = self.load_batch_summary(index)
            if summary:
                summaries.append(summary)
            else:
                logger.warning(f"Missing batch summary for index {index}")
        return summaries

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _read_json(path: Path) -> dict:
        start = time.perf_counter()
        logger.debug("Disk read start | path=%s", path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            logger.debug(
                "Disk read failed | path=%s elapsed=%.3fs",
                path,
                time.perf_counter() - start,
                exc_info=True,
            )
            raise
        logger.debug(
            "Disk read end | path=%s elapsed=%.3fs",
            path,
            time.perf_counter() - start,
        )
        return data

    @staticmethod
    def _write_json(path: Path, data: dict):
        start = time.perf_counter()
        logger.debug("Disk write start | path=%s", path)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            logger.debug(
                "Disk write failed | path=%s elapsed=%.3fs",
                path,
                time.perf_counter() - start,
                exc_info=True,
            )
            raise
        logger.debug(
            "Disk write end | path=%s elapsed=%.3fs",
            path,
            time.perf_counter() - start,
        )

    @staticmethod
    def _index_from_filename(path: Path) -> Optional[int]:
        digits = path.stem.rsplit("_", 1)[-1]
        if not digits.isdigit():
            return None
        return int(digits)
