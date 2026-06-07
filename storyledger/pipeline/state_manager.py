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
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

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

def empty_story_state() -> dict:
    return {
        "schema_version": 2,
        "main_plot": "",
        "timeline": [],
        "characters": {},
        "character_relations": [],
        "factions": {},
        "entity_aliases": {},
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
        self._state_deltas_dir = self._dir / "state_deltas"
        self._checkpoint_path = self._dir / "checkpoint.json"
        self._state_path = self._dir / "story_state.json"

        self._dir.mkdir(parents=True, exist_ok=True)
        self._chunks_dir.mkdir(exist_ok=True)
        self._batches_dir.mkdir(exist_ok=True)
        self._state_deltas_dir.mkdir(exist_ok=True)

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
        done = set(self._checkpoint.processed_state_updates)
        for i in range(batch_index):
            if i not in done:
                return i
        return None

    def build_story_state_context(self, batch_summary: dict) -> dict:
        state = self._story_state or empty_story_state()
        related = self._extract_batch_entities(batch_summary)
        related = self._expand_related_entities(related, state.get("entity_aliases", {}))

        recent_timeline = self._recent_items(state.get("timeline", []), limit=30)
        relevant_timeline = self._filter_items_by_entities(
            state.get("timeline", []),
            related,
            limit=20,
        )

        context = {
            "schema_version": state.get("schema_version", 2),
            "context_kind": "bounded_story_state_context",
            "batch_index": batch_summary.get("batch_index") if isinstance(batch_summary, dict) else None,
            "global_brief": self._tail_text(state.get("main_plot", ""), 4000),
            "recent_timeline": self._dedupe_items(relevant_timeline + recent_timeline),
            "relevant_characters": self._relevant_characters(state, related),
            "relevant_relations": self._relevant_relations(state, related),
            "relevant_factions": self._relevant_factions(state, related),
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
            "entity_aliases": self._relevant_aliases(state, related),
            "worldbuilding_brief": self._worldbuilding_brief(state, related),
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
        state = self._story_state or empty_story_state()
        state.setdefault("schema_version", 2)
        state.setdefault("main_plot", "")
        state.setdefault("timeline", [])
        state.setdefault("characters", {})
        state.setdefault("character_relations", [])
        state.setdefault("factions", {})
        state.setdefault("entity_aliases", {})
        state.setdefault("worldbuilding", {
            "rules": [],
            "locations": [],
            "items": [],
            "other": [],
        })
        state.setdefault("foreshadowing", {"open": [], "resolved": []})
        state.setdefault("filler_log", [])

        self._merge_entity_aliases(state, delta.get("entity_aliases_upsert", {}))
        self._append_main_plot(state, delta.get("main_plot_append", ""))
        self._append_unique_items(state["timeline"], delta.get("timeline_append", []))
        self._upsert_characters(state, delta.get("upsert_characters", {}))
        self._upsert_relations(state, delta.get("upsert_character_relations", []))
        self._upsert_factions(state, delta.get("upsert_factions", {}))
        self._append_worldbuilding(state, delta.get("worldbuilding_append", {}))
        self._append_unique_items(
            state["foreshadowing"].setdefault("open", []),
            delta.get("foreshadowing_open_append", []),
        )
        self._resolve_foreshadowing(state, delta.get("foreshadowing_resolve", []))
        self._append_unique_items(state["filler_log"], delta.get("filler_log_append", []))

        self.update_story_state(state)
        return state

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

        for event in batch_summary.get("key_events", []) or []:
            if isinstance(event, dict):
                related.update(cls._strings_from(event.get("characters", [])))

        changes = batch_summary.get("state_changes", {}) or {}
        if isinstance(changes, dict):
            for char in changes.get("characters", []) or []:
                if isinstance(char, dict):
                    related.update(cls._strings_from(char.get("canonical_name", "")))
                    related.update(cls._strings_from(char.get("aliases", [])))

            for rel in changes.get("relations", []) or []:
                if isinstance(rel, dict):
                    related.update(cls._strings_from(rel.get("from", "")))
                    related.update(cls._strings_from(rel.get("to", "")))

            for faction in changes.get("factions", []) or []:
                if isinstance(faction, dict):
                    related.update(cls._strings_from(faction.get("canonical_name", "")))
                    related.update(cls._strings_from(faction.get("aliases", [])))
                    related.update(cls._strings_from(faction.get("members", [])))

            for item in changes.get("worldbuilding", []) or []:
                if isinstance(item, dict):
                    related.update(cls._strings_from(item.get("name", "")))

        for thread_key in ("open_threads", "resolved_threads"):
            for thread in batch_summary.get(thread_key, []) or []:
                if isinstance(thread, dict):
                    related.update(cls._strings_from(thread.get("related_entities", [])))

        for entity in batch_summary.get("entity_registry_delta", []) or []:
            if isinstance(entity, dict):
                related.update(cls._strings_from(entity.get("canonical_name", "")))
                related.update(cls._strings_from(entity.get("aliases", [])))

        return {name for name in related if name}

    @staticmethod
    def _expand_related_entities(related: set[str], aliases: object) -> set[str]:
        expanded = set(related)
        if not isinstance(aliases, dict):
            return expanded

        changed = True
        while changed:
            changed = False
            for alias, canonical in aliases.items():
                alias = str(alias).strip()
                canonical = str(canonical).strip()
                if not alias or not canonical:
                    continue
                if alias in expanded and canonical not in expanded:
                    expanded.add(canonical)
                    changed = True
                if canonical in expanded and alias not in expanded:
                    expanded.add(alias)
                    changed = True
        return expanded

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
            aliases = cls._strings_from(info.get("aliases", []))
            if name not in related and not any(alias in related for alias in aliases):
                continue
            result[name] = {
                "aliases": aliases,
                "status": cls._tail_text(info.get("status", ""), 800),
                "goals": cls._tail_text(info.get("goals", ""), 800),
                "abilities": info.get("abilities", []) if isinstance(info.get("abilities"), list) else [],
                "recent_development": cls._tail_text(info.get("development", ""), 1200),
            }
        return result

    @classmethod
    def _relevant_relations(cls, state: dict, related: set[str]) -> list:
        relations = state.get("character_relations", [])
        if not isinstance(relations, list) or not related:
            return []

        result = []
        for rel in relations:
            if not isinstance(rel, dict):
                continue
            source = str(rel.get("from") or "").strip()
            target = str(rel.get("to") or "").strip()
            if source not in related and target not in related:
                continue
            result.append({
                "from": source,
                "to": target,
                "relation": cls._tail_text(rel.get("relation", ""), 600),
                "change": cls._tail_text(rel.get("change", ""), 600),
                "recent_history": cls._tail_text(rel.get("history", ""), 1000),
            })
        return result[-50:]

    @classmethod
    def _relevant_factions(cls, state: dict, related: set[str]) -> dict:
        factions = state.get("factions", {})
        if not isinstance(factions, dict) or not related:
            return {}

        result = {}
        for name, info in factions.items():
            info = info if isinstance(info, dict) else {}
            aliases = cls._strings_from(info.get("aliases", []))
            members = cls._strings_from(info.get("members", []))
            if (
                name not in related
                and not any(alias in related for alias in aliases)
                and not any(member in related for member in members)
            ):
                continue
            result[name] = {
                "aliases": aliases,
                "status": cls._tail_text(info.get("status", ""), 800),
                "members": members,
                "goals": cls._tail_text(info.get("goals", ""), 800),
                "relations": info.get("relations", []) if isinstance(info.get("relations"), list) else [],
                "recent_development": cls._tail_text(info.get("development", ""), 1200),
            }
        return result

    @classmethod
    def _relevant_aliases(cls, state: dict, related: set[str]) -> dict:
        aliases = state.get("entity_aliases", {})
        if not isinstance(aliases, dict) or not related:
            return {}
        result = {}
        for alias, canonical in aliases.items():
            alias_text = str(alias).strip()
            canonical_text = str(canonical).strip()
            if alias_text in related or canonical_text in related:
                result[alias_text] = canonical_text
        return result

    @classmethod
    def _worldbuilding_brief(cls, state: dict, related: set[str]) -> dict:
        world = state.get("worldbuilding", {})
        if not isinstance(world, dict):
            return {"rules": [], "locations": [], "items": [], "other": []}

        result = {}
        for key in ("rules", "locations", "items", "other"):
            values = world.get(key, [])
            if not isinstance(values, list):
                result[key] = []
                continue
            relevant = cls._filter_items_by_entities(values, related, limit=20)
            recent = cls._recent_items(values, limit=10)
            result[key] = cls._dedupe_items(relevant + recent)
        return result

    @classmethod
    def _append_unique_items(cls, target: list, items: object):
        if not isinstance(items, list):
            seen = {cls._canonical_key(item) for item in target}
        for item in items:
            key = cls._canonical_key(item)
            if key and key not in seen:
                target.append(item)
                seen.add(key)

    @staticmethod
    def _merge_entity_aliases(state: dict, aliases: object):
        if not isinstance(aliases, dict):
            return
        target = state.setdefault("entity_aliases", {})
        for alias, canonical in aliases.items():
            alias = str(alias).strip()
            canonical = str(canonical).strip()
            if alias and canonical:
                target[alias] = canonical

    @staticmethod
    def _append_main_plot(state: dict, text: object):
        text = str(text or "").strip()
        if not text:
            return
        current = str(state.get("main_plot") or "").strip()
        if text in current:
            return
        state["main_plot"] = f"{current}\n\n{text}".strip() if current else text

    @classmethod
    def _merge_list_field(cls, target: dict, field: str, values: object):
        existing = target.setdefault(field, [])
        if not isinstance(existing, list):
            existing = [existing] if existing else []
            target[field] = existing
        incoming = values if isinstance(values, list) else ([values] if values else [])
        cls._append_unique_items(existing, incoming)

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
            return
            return
            target[field] = f"{current}；{value}"

    @classmethod
    def _upsert_characters(cls, state: dict, updates: object):
        if not isinstance(updates, dict):
            return
        characters = state.setdefault("characters", {})
        aliases = state.setdefault("entity_aliases", {})
        for name, info in updates.items():
            if not isinstance(info, dict):
                continue
            canonical = str(info.get("canonical_name") or name).strip()
            if not canonical:
                continue
            current = characters.setdefault(canonical, {
                "aliases": [],
                "status": "",
                "goals": "",
                "abilities": [],
                "development": "",
            })
            cls._merge_list_field(current, "aliases", info.get("aliases", []))
            for alias in current.get("aliases", []):
                aliases[str(alias)] = canonical
            for field in ("status", "goals"):
                value = str(info.get(field) or "").strip()
                if value:
                    current[field] = value
            cls._merge_list_field(current, "abilities", info.get("abilities", []))
            cls._append_text_field(current, "development", info.get("development", ""))

    @classmethod
    def _upsert_relations(cls, state: dict, updates: object):
        if not isinstance(updates, list):
            return
        relations = state.setdefault("character_relations", [])
        for rel in updates:
            if not isinstance(rel, dict):
                continue
            source = str(rel.get("from") or "").strip()
            target = str(rel.get("to") or "").strip()
            if not source or not target:
                continue
            existing = None
            for item in relations:
                if item.get("from") == source and item.get("to") == target:
                    existing = item
                    break
            if existing is None:
                existing = {"from": source, "to": target, "relation": "", "history": ""}
                relations.append(existing)
            for field in ("relation", "change"):
                value = str(rel.get(field) or "").strip()
                if value:
                    existing[field] = value
            cls._append_text_field(existing, "history", rel.get("history_append", ""))

    @classmethod
    def _upsert_factions(cls, state: dict, updates: object):
        if not isinstance(updates, dict):
            return
        factions = state.setdefault("factions", {})
        aliases = state.setdefault("entity_aliases", {})
        for name, info in updates.items():
            if not isinstance(info, dict):
                continue
            canonical = str(info.get("canonical_name") or name).strip()
            if not canonical:
                continue
            current = factions.setdefault(canonical, {
                "aliases": [],
                "status": "",
                "members": [],
                "goals": "",
                "relations": [],
                "development": "",
            })
            cls._merge_list_field(current, "aliases", info.get("aliases", []))
            for alias in current.get("aliases", []):
                aliases[str(alias)] = canonical
            for field in ("status", "goals"):
                value = str(info.get(field) or "").strip()
                if value:
                    current[field] = value
            cls._merge_list_field(current, "members", info.get("members", []))
            cls._merge_list_field(current, "relations", info.get("relations", []))
            cls._append_text_field(current, "development", info.get("development", ""))

    @classmethod
    def _append_worldbuilding(cls, state: dict, updates: object):
        if not isinstance(updates, dict):
            return
        world = state.setdefault("worldbuilding", {})
        category_map = {
            "rules": "rules",
            "locations": "locations",
            "items": "items",
            "other": "other",
            "rule": "rules",
            "location": "locations",
            "item": "items",
        }
        for key, values in updates.items():
            target_key = category_map.get(str(key), "other")
            target = world.setdefault(target_key, [])
            cls._append_unique_items(target, values if isinstance(values, list) else [values])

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
