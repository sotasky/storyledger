from __future__ import annotations

"""
Canonical StoryLedger v3 schema definitions.

This module is intentionally small: it documents the fields the current
pipeline produces and consumes, and avoids carrying old v2 compatibility fields.
"""

SCHEMA_VERSION = 3

STORY_STATE_FIELDS = (
    "schema_version",
    "main_plot",
    "timeline",
    "characters",
    "foreshadowing",
    "filler_log",
)

BATCH_SUMMARY_FIELDS = (
    "schema_version",
    "batch_index",
    "chunk_range",
    "chapters",
    "summary",
    "key_events",
    "character_state_changes",
    "open_threads",
    "resolved_threads",
    "discarded_filler",
)

STATE_DELTA_FIELDS = (
    "schema_version",
    "state_update_index",
    "batch_range",
    "main_plot_append",
    "timeline_append",
    "upsert_characters",
    "foreshadowing_open_append",
    "foreshadowing_resolve",
    "filler_log_append",
)
