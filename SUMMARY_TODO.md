# StoryLedger Summary TODO

After the current novel run finishes, revisit the summary pipeline with these changes.

## Keep Current Run Stable

- Do not change chunk/batch prompt schemas until the current novel finishes.
- Keep Story State updates disabled during the current run.
- Preserve existing `.progress/chunks` and `.progress/batches` outputs.

## Planned Improvements

1. Add entity normalization.
   - Track `canonical_name`, `aliases`, `entity_type`, and evidence/source.
   - Purpose: reduce duplicate characters/factions caused by nicknames, titles, or inconsistent model wording.

2. Add event ordering and source metadata.
   - Track `chunk_index`, `chapter_hint`, `sequence_in_chunk`, `event_type`, `importance`, and short evidence quotes.
   - Purpose: make timeline merging deterministic and auditable.

3. Redesign batch summary structure.
   - Split batch output into fields such as `plot_core`, `state_changes`, `open_threads`, `resolved_threads`, and `discarded_filler`.
   - Purpose: avoid losing side plots, character state changes, and foreshadowing in one compressed `plot_summary`.

4. Replace full Story State rewriting with delta updates.
   - Model should output append/upsert/resolve operations instead of a full rewritten state.
   - Program code should merge deltas deterministically.
   - Purpose: avoid later batches overwriting or compressing earlier story content.

## Migration Notes

- Existing chunk and batch summaries still have value, especially for generating first-pass deltas.
- Items 1-3 are best from raw chunks for maximum quality, but a compatibility converter can preserve value from current outputs.
- Item 4 is the main reason Story State updates were disabled: full-state rewriting tends to retain only recent batches, drift, and compress old plot due to context/output limits.
