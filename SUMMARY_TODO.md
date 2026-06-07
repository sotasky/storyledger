# StoryLedger Summary Notes

This project now assumes the v2 pipeline as the only supported path.

## Current Design

- Chunk summary schema v2 extracts entity normalization, aliases, source metadata, event order, event type, importance, and short evidence quotes.
- Batch summary schema v2 uses `plot_core`, `key_events`, `state_changes`, `open_threads`, `resolved_threads`, `discarded_filler`, and `entity_registry_delta`.
- Story State updates use model-produced deltas plus deterministic program-side merging instead of full-state rewriting.
- LLM generation uses low temperature and OpenAI-compatible JSON mode, with endpoint fallback only for JSON-mode support.
- Chunk processing uses previous chunk summary context plus configurable raw text overlap.
- Recommended default for new runs is `chunking.overlap_tokens: 200` with `chunk_tokens: 2000`, roughly 10% overlap.
- Progress is isolated per input file under `.progress/<input_filename>/<extension>/`, for example `.progress/雪中悍刀行/txt/`.
