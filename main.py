#!/usr/bin/env python3
"""
StoryLedger — Main Entry Point

Usage:
    python main.py                         # uses config.yaml defaults
    python main.py --config config.yaml    # specify config file
    python main.py --input novel.txt       # override input file
    python main.py --reset                 # clear progress and start fresh
"""

import argparse
import logging
import sys
from pathlib import Path

from storyledger.config import Config
from storyledger.readers.txt import get_reader
from storyledger.llm.router import LLMRouter, graceful_stop_requested
from storyledger.pipeline.chunker import Chunker
from storyledger.pipeline.state_manager import StateManager, progress_dir_for_input
from storyledger.pipeline.summarizer import Summarizer
from storyledger.pipeline.exporter import Exporter


# ── Logging setup ─────────────────────────────────────────────────────────────

def setup_logging(level: str):
    fmt = "%(asctime)s [%(levelname)s] %(name)s — %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        handlers=[logging.StreamHandler(sys.stdout)],
    )


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run(config: Config):
    logger = logging.getLogger("storyledger.main")

    # ── 1. Read novel ─────────────────────────────────────────────────────────
    logger.info(f"Reading novel: {config.input.file}")
    reader = get_reader(config.input.file)
    raw_text = reader.read(config.input.file, config.input.encoding)
    logger.info(
        f"Loaded {raw_text.metadata.get('char_count', 0):,} characters "
        f"from {raw_text.metadata.get('filename', config.input.file)}"
    )

    # ── 2. Chunk ──────────────────────────────────────────────────────────────
    logger.info("Splitting text into chunks...")
    chunker = Chunker(config.chunking)
    chunks = chunker.split(raw_text.content)
    logger.info(f"Total chunks: {len(chunks)}")

    # ── 3. Init state, LLM, summarizer ───────────────────────────────────────
    progress_dir = progress_dir_for_input(config.progress.dir, config.input.file)
    logger.info(f"Progress dir: {progress_dir}")
    state = StateManager(str(progress_dir))
    state.set_total_chunks(len(chunks))

    router = LLMRouter(config.llm)
    summarizer = Summarizer(router, state)

    # ── 4. Process chunks → batch summaries → story state ────────────────────
    batch_size = config.chunking.batch_size
    total_batches = (len(chunks) + batch_size - 1) // batch_size

    logger.info(
        f"Processing {len(chunks)} chunks in {total_batches} batches "
        f"(batch_size={batch_size})"
    )
    if not config.story_state.enabled:
        logger.info("Story State delta updates disabled by config.")
    blocked_state_delta_at = None

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(chunks))
        batch_chunks = chunks[start:end]

        logger.info(
            f"\n{'='*60}\n"
            f"Batch {batch_idx + 1}/{total_batches} "
            f"(chunks {start}–{end - 1})\n"
            f"{'='*60}"
        )

        # 4a. Summarize each chunk in this batch
        # is_chunk_done() checked inside summarize_chunk; already-done chunks load from cache
        for chunk in batch_chunks:
            summarizer.summarize_chunk(chunk)
            if graceful_stop_requested():
                logger.info(
                    "Graceful stop: current chunk was saved. Exiting before "
                    "starting another LLM request."
                )
                return

        # 4b. Merge chunk summaries → batch summary
        # is_batch_summary_done() checked inside summarize_batch; loads from cache if done
        chunk_indices = [c.index for c in batch_chunks]
        batch_summary = summarizer.summarize_batch(batch_idx, chunk_indices)
        if state.has_parse_error(batch_summary):
            logger.error(
                f"Batch {batch_idx + 1}/{total_batches} has invalid JSON output; "
                "saved error record, left it unmarked, continuing."
            )
            if graceful_stop_requested():
                logger.info(
                    "Graceful stop: current batch error record was saved. Exiting."
                )
                return
            continue
        state.mark_batch_summary_done(batch_idx)
        if graceful_stop_requested():
            logger.info(
                "Graceful stop: current batch summary was saved and marked done. "
                "Exiting before starting another LLM request."
            )
            return

        # 4c. Update global Story State with deterministic delta merge if enabled.
        if config.story_state.enabled and not state.is_state_update_done(batch_idx):
            if blocked_state_delta_at is not None:
                logger.error(
                    "Story State delta %s skipped: delta %s failed earlier. "
                    "Chunk and batch summaries can continue, but Story State "
                    "delta updates must be rerun from the failed delta.",
                    batch_idx,
                    blocked_state_delta_at,
                )
            else:
                summarizer.update_story_state(batch_summary, batch_index=batch_idx)
                if graceful_stop_requested():
                    logger.info(
                        "Graceful stop: current Story State update was saved. Exiting."
                    )
                    return
                if not state.is_state_update_done(batch_idx):
                    blocked_state_delta_at = batch_idx
                    logger.error(
                        "Story State delta %s failed and was not marked done. "
                        "Later Story State delta LLM requests will be skipped in "
                        "this run; rerun after adjusting the failure.",
                        batch_idx,
                    )

        logger.info(f"Batch {batch_idx + 1}/{total_batches} complete.")

    # ── 5. Export ─────────────────────────────────────────────────────────────
    logger.info("\nExporting final Story State...")
    exporter = Exporter(config.output.dir, config.output.formats)
    exported_files = exporter.export(
        story_state=state.story_state,
        source_file=config.input.file,
    )
    logger.info("✅ Done! Exported files:")
    for f in exported_files:
        logger.info(f"   {f}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    from dotenv import load_dotenv
    load_dotenv()  # Load environment variables from .env if present
    parser = argparse.ArgumentParser(
        description="StoryLedger: Incremental story graph builder for long-form novels."
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config.yaml (default: config.yaml)"
    )
    parser.add_argument(
        "--input", default=None,
        help="Override input novel file path"
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Clear all progress and start from scratch"
    )
    args = parser.parse_args()

    # Load config
    if not Path(args.config).exists():
        print(f"Error: config file not found: {args.config}")
        sys.exit(1)

    config = Config(args.config)
    setup_logging(config.logging.level)
    logger = logging.getLogger("storyledger.main")

    # Override input if specified
    if args.input:
        config.input.file = args.input

    # Reset progress
    if args.reset:
        import shutil
        progress_dir = progress_dir_for_input(config.progress.dir, config.input.file)
        if progress_dir.exists():
            shutil.rmtree(progress_dir)
            logger.info(f"Progress cleared: {progress_dir}")

    try:
        run(config)
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user. Progress saved — run again to resume.")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
