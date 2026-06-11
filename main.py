#!/usr/bin/env python3
"""
StoryLedger main entry point.

Usage:
    python main.py
    python main.py --config config.yaml
    python main.py --input novel.txt
    python main.py --reset
"""

from __future__ import annotations

import argparse
import logging
import queue
import re
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from storyledger.config import Config
from storyledger.readers.txt import get_reader
from storyledger.llm.router import (
    LLMRouter,
    graceful_stop_requested,
    request_graceful_stop,
)
from storyledger.pipeline.chunker import Chunker
from storyledger.pipeline.state_manager import StateManager, progress_dir_for_input
from storyledger.pipeline.summarizer import Summarizer
from storyledger.pipeline.exporter import Exporter


BATCH_SUMMARY_POOL_SIZE = 4
STATE_UPDATE_POLL_SECONDS = 30


def _batch_overlap_context(chunks: list, start_chunk_index: int, overlap_tokens: int) -> dict:
    if overlap_tokens <= 0 or start_chunk_index <= 0:
        return {}

    max_chars = overlap_tokens * 2
    selected = []
    total_chars = 0
    for chunk in reversed(chunks[:start_chunk_index]):
        selected.append(chunk)
        total_chars += len(chunk.text)
        if total_chars >= max_chars:
            break
    selected.reverse()
    if not selected:
        return {}

    text = "\n\n".join(chunk.text for chunk in selected)
    if len(text) > max_chars:
        text = text[-max_chars:]
    return {
        "source": "previous_batch_tail_context_only",
        "chunk_range": {
            "start": selected[0].index,
            "end": selected[-1].index,
        },
        "approx_tokens": max(1, len(text) // 2),
        "text": text,
    }


def _safe_log_file(log_dir: str, input_file: str) -> Path:
    input_path = Path(input_file)
    stem = input_path.stem or "storyledger"
    ext = input_path.suffix.lstrip(".").lower() or "no_ext"
    safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem).strip(" ._")
    safe_ext = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", ext).strip(" ._")
    return Path(log_dir) / f"{safe_stem or 'storyledger'}_{safe_ext or 'no_ext'}.log"


def setup_logging(level: str, log_dir: str, input_file: str):
    fmt = "%(asctime)s [%(levelname)s] %(name)s - %(message)s"
    log_file = _safe_log_file(log_dir, input_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    app_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=app_level,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="a", encoding="utf-8"),
        ],
    )
    logging.getLogger("storyledger").setLevel(app_level)
    logging.getLogger("storyledger.main").setLevel(app_level)
    blocked_debug_loggers = (
        "openai._base_client",
    )
    for logger_name in blocked_debug_loggers:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def run(config: Config, dry_run_one: bool = False):
    """
    Run one complete StoryLedger job.

    The pipeline reads the configured input file, splits it into chunks, creates
    independent batch summaries in a fixed-size worker pool, and lets one
    serial state-delta worker merge completed contiguous batch-summary ranges
    into the global Story State. When all work is complete, the final Story
    State is exported in the configured output formats.

    When dry_run_one is true, only the first pending batch summary is generated
    as a preview under batch_dry_run_one/. The real batches directory,
    checkpoint, Story State deltas, and final exports are left untouched.
    """
    logger = logging.getLogger("storyledger.main")

    # Load the source novel once. Everything downstream works from this in-memory
    # raw text plus checkpoint files under the input-specific progress directory.
    logger.info("Reading novel: %s", config.input.file)
    reader = get_reader(config.input.file)
    raw_text = reader.read(config.input.file, config.input.encoding)
    logger.info(
        "Loaded %s characters from %s",
        f"{raw_text.metadata.get('char_count', 0):,}",
        raw_text.metadata.get("filename", config.input.file),
    )

    # Split the novel into ordered chunks. Batch summaries are built from these
    # chunks directly, so chunk indices are the stable ordering key for resume.
    logger.info("Splitting text into chunks...")
    chunker = Chunker(config.chunking)
    chunks = chunker.split(raw_text.content)
    logger.info("Total chunks: %s", len(chunks))

    # StateManager owns all durable progress: checkpoint, batch summaries,
    # state deltas, and the current story_state.json.
    progress_dir = progress_dir_for_input(config.progress.dir, config.input.file)
    logger.info("Progress dir: %s", progress_dir)
    state = StateManager(str(progress_dir))
    if not dry_run_one:
        state.set_total_chunks(len(chunks))
    else:
        logger.info(
            "Dry-run-one enabled: checkpoint, batches, state deltas, and exports will not be updated."
        )

    # LLMRouter handles model routing/retry/rate limits; Summarizer turns chunks
    # into batch summaries and batch-summary groups into state deltas.
    router = LLMRouter(config.llm)
    summarizer = Summarizer(router, state)

    batch_size = max(1, config.chunking.batch_size)
    state_update_batch_size = max(1, config.chunking.state_update_batch_size)
    batch_overlap_tokens = max(0, config.chunking.batch_overlap_tokens)
    stop_event = threading.Event()
    batch_work_complete = threading.Event()
    state_errors: queue.Queue[BaseException] = queue.Queue()

    logger.info(
        (
            "Processing %s chunks with append-only scheduling "
            "(batch_size=%s, state_update_batch_size=%s, batch_overlap_tokens=%s)"
        ),
        len(chunks),
        batch_size,
        state_update_batch_size,
        batch_overlap_tokens,
    )
    if not config.story_state.enabled:
        logger.info("Story State delta updates disabled by config.")

    def process_state_updates(allow_partial: bool) -> bool:
        """
        Merge ready batch summaries into Story State deltas.

        Only contiguous, not-yet-merged batch indices are considered ready. This
        preserves story order even when later batch-summary workers finish first.
        A partial final delta is allowed only after all batch work is complete.
        """
        if not config.story_state.enabled:
            return True

        while True:
            pending_batch_indices = state.pending_batch_indices_for_state_update()
            if not pending_batch_indices:
                return True
            if len(pending_batch_indices) < state_update_batch_size and not allow_partial:
                logger.info(
                    "State update waits for %s more batch summary(s).",
                    state_update_batch_size - len(pending_batch_indices),
                )
                return True

            batch_indices = pending_batch_indices[:state_update_batch_size]
            state_update_idx = state.next_state_update_index()
            missing_prior_state_delta = state.first_missing_state_update_before(
                state_update_idx
            )
            if missing_prior_state_delta is not None:
                raise RuntimeError(
                    "Story State delta chain is incomplete: "
                    f"missing delta {missing_prior_state_delta} before state update "
                    f"{state_update_idx}. Rerun from the failed delta before continuing."
                )

            batch_summaries = state.load_batch_summaries(batch_indices)
            if len(batch_summaries) != len(batch_indices):
                missing = sorted(
                    set(batch_indices)
                    - {
                        summary.get("batch_index")
                        for summary in batch_summaries
                        if summary.get("batch_index") is not None
                    }
                )
                raise RuntimeError(
                    f"Cannot build state update {state_update_idx}; "
                    f"missing batch summaries: {missing}"
                )

            logger.info(
                "State update %s: merging batch summaries %s-%s | pending batch summaries before merge: %s, remaining after this: %s.",
                state_update_idx,
                batch_indices[0],
                batch_indices[-1],
                len(pending_batch_indices),
                max(0, len(pending_batch_indices) - len(batch_indices)),
            )
            summarizer.update_story_state(
                batch_summaries,
                state_update_index=state_update_idx,
                batch_range=(batch_indices[0], batch_indices[-1]),
            )
            if graceful_stop_requested():
                logger.info("Graceful stop: current Story State update was saved.")
                return False
            if not state.is_state_update_done(state_update_idx):
                raise RuntimeError(
                    f"Story State delta {state_update_idx} failed and was not applied. "
                    "Rerun after fixing the saved delta error before continuing."
                )

    def state_update_worker():
        """
        Poll for ready state-delta work on one dedicated serial thread.

        The worker wakes every STATE_UPDATE_POLL_SECONDS while batch summaries
        are still running, then wakes immediately for the final pass once the
        batch scheduler marks all batch work complete.
        """
        if not config.story_state.enabled:
            return

        logger.info(
            "State update worker started (serial, poll_seconds=%s).",
            STATE_UPDATE_POLL_SECONDS,
        )
        while not stop_event.is_set():
            try:
                allow_partial = batch_work_complete.is_set()
                if not process_state_updates(allow_partial=allow_partial):
                    stop_event.set()
                    return
                if batch_work_complete.is_set():
                    if not state.pending_batch_indices_for_state_update():
                        return
            except BaseException as exc:
                state_errors.put(exc)
                stop_event.set()
                return

            if batch_work_complete.wait(timeout=STATE_UPDATE_POLL_SECONDS):
                continue

    def raise_state_worker_error_if_any():
        try:
            exc = state_errors.get_nowait()
        except queue.Empty:
            return
        raise exc

    def build_batch_tasks() -> list[tuple[int, list]]:
        """
        Build append-only batch-summary tasks from chunks not marked done.

        Batch indices are assigned before scheduling so concurrent workers never
        race on state.next_batch_index().
        """
        pending_chunks = [
            chunk for chunk in chunks
            if chunk.index not in state.processed_chunk_indices
        ]
        first_batch_idx = state.next_batch_index()
        tasks = []
        for offset in range(0, len(pending_chunks), batch_size):
            tasks.append((
                first_batch_idx + len(tasks),
                pending_chunks[offset:offset + batch_size],
            ))
        return tasks

    def process_batch_task(
        batch_idx: int,
        batch_chunks: list,
        dry_run: bool = False,
    ) -> int:
        """
        Summarize one independent batch and mark its chunks/checkpoint complete.

        Each batch writes a distinct batch_XXXX.json file, so these tasks can
        run safely in parallel. Checkpoint writes are synchronized by
        StateManager.
        """
        if graceful_stop_requested() or stop_event.is_set():
            return batch_idx

        start = batch_chunks[0].index
        end = batch_chunks[-1].index
        done_batches = len(state.processed_batch_summary_indices)
        overlap_context = _batch_overlap_context(
            chunks,
            start,
            batch_overlap_tokens,
        )

        logger.info(
            "\n%s\nBatch %s (chunks %s-%s) | chunks %s/%s done | batches %s done | overlap context ~%s tokens\n%s",
            "=" * 60,
            batch_idx,
            start,
            end,
            len(state.processed_chunk_indices),
            len(chunks),
            done_batches,
            overlap_context.get("approx_tokens", 0),
            "=" * 60,
        )

        batch_summary = summarizer.summarize_batch(
            batch_idx,
            batch_chunks,
            overlap_context=overlap_context,
            save=not dry_run,
            use_cache=not dry_run,
        )
        if state.has_parse_error(batch_summary):
            logger.error(
                "Batch %s has invalid JSON output; saved error record and left it unmarked.",
                batch_idx,
            )
            if graceful_stop_requested():
                logger.info("Graceful stop: current batch error record was saved.")
                return batch_idx
            raise RuntimeError(
                f"Batch summary {batch_idx} is invalid. Fix or regenerate it "
                "before continuing Story State updates."
            )

        if dry_run:
            path = state.save_batch_dry_run_one(batch_idx, batch_summary)
            logger.info(
                "Dry-run-one complete: preview batch saved without checkpoint changes: %s",
                path,
            )
            return batch_idx

        state.mark_batch_summary_done(batch_idx)
        state.mark_chunks_done([chunk.index for chunk in batch_chunks])
        logger.info("Batch %s: saved and marked done.", batch_idx)
        return batch_idx

    # Prepare all pending batch-summary tasks, start the single state-delta
    # worker, then feed at most BATCH_SUMMARY_POOL_SIZE tasks to the pool.
    batch_tasks = build_batch_tasks()
    if dry_run_one:
        if not batch_tasks:
            logger.info("Dry-run-one: no pending chunks to summarize.")
            return
        batch_idx, batch_chunks = batch_tasks[0]
        logger.info(
            "Dry-run-one: summarizing only batch %s and writing to batch_dry_run_one/.",
            batch_idx,
        )
        process_batch_task(batch_idx, batch_chunks, dry_run=True)
        return

    logger.info(
        "Batch summary scheduler started (pool_size=%s, pending_batches=%s).",
        BATCH_SUMMARY_POOL_SIZE,
        len(batch_tasks),
    )

    state_thread = threading.Thread(
        target=state_update_worker,
        name="storyledger-state-delta-worker",
        daemon=True,
    )
    state_thread.start()

    batch_error: BaseException | None = None
    try:
        next_task_index = 0
        futures = {}

        with ThreadPoolExecutor(
            max_workers=BATCH_SUMMARY_POOL_SIZE,
            thread_name_prefix="storyledger-batch-summary",
        ) as executor:
            def submit_ready_batches():
                """Keep the batch-summary pool full until all tasks are submitted."""
                nonlocal next_task_index
                while (
                    len(futures) < BATCH_SUMMARY_POOL_SIZE
                    and next_task_index < len(batch_tasks)
                    and not graceful_stop_requested()
                    and not stop_event.is_set()
                ):
                    batch_idx, batch_chunks = batch_tasks[next_task_index]
                    futures[executor.submit(process_batch_task, batch_idx, batch_chunks)] = batch_idx
                    next_task_index += 1

            submit_ready_batches()
            while futures:
                # Surface state-worker failures promptly while the main thread is
                # otherwise waiting for batch futures to complete.
                raise_state_worker_error_if_any()
                done, _ = wait(
                    futures,
                    timeout=1,
                    return_when=FIRST_COMPLETED,
                )
                if not done:
                    continue

                for future in done:
                    batch_idx = futures.pop(future)
                    try:
                        future.result()
                    except BaseException as exc:
                        batch_error = exc
                        stop_event.set()
                        logger.error("Batch %s failed: %s", batch_idx, exc)
                        raise

                submit_ready_batches()
    except KeyboardInterrupt:
        # First Ctrl+C requests a graceful stop: no more work is scheduled, but
        # in-flight LLM calls are allowed to finish and save their current result.
        request_graceful_stop("parallel batch summaries")
        stop_event.set()
        logger.info(
            "Graceful stop: waiting for in-flight batch summaries to finish saving."
        )
        batch_error = None
    finally:
        if batch_error is None and not graceful_stop_requested() and not stop_event.is_set():
            batch_work_complete.set()
        else:
            stop_event.set()

        state_thread.join()

    raise_state_worker_error_if_any()

    # A graceful stop exits after saving progress. Normal completion reaches the
    # export step below.
    if graceful_stop_requested() or stop_event.is_set():
        logger.info("Stopped before final export. Progress saved.")
        return

    # Export only after all batch summaries and required state deltas have been
    # applied to the Story State.
    logger.info("\nExporting final Story State...")
    exporter = Exporter(config.output.dir, config.output.formats)
    exported_files = exporter.export(
        story_state=state.story_state,
        source_file=config.input.file,
    )
    logger.info("Done. Exported files:")
    for path in exported_files:
        logger.info("   %s", path)


def main():
    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(
        description="StoryLedger: incremental story summary builder for long novels."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument("--input", default=None, help="Override input novel file path")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear all progress and start from scratch",
    )
    parser.add_argument(
        "--dry-run-one",
        action="store_true",
        help=(
            "Generate only one pending batch summary preview under "
            "progress/<book>/<ext>/batch_dry_run_one without checkpoint/export updates"
        ),
    )
    args = parser.parse_args()

    if not Path(args.config).exists():
        print(f"Error: config file not found: {args.config}")
        sys.exit(1)

    config = Config(args.config)
    if args.input:
        config.input.file = args.input

    setup_logging(config.logging.level, config.logging.dir, config.input.file)
    logger = logging.getLogger("storyledger.main")
    logger.info("Log file: %s", _safe_log_file(config.logging.dir, config.input.file))

    if args.reset:
        import shutil

        progress_dir = progress_dir_for_input(config.progress.dir, config.input.file)
        if progress_dir.exists():
            shutil.rmtree(progress_dir)
            logger.info("Progress cleared: %s", progress_dir)

    try:
        run(config, dry_run_one=args.dry_run_one)
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user. Progress saved; run again to resume.")
        sys.exit(0)
    except Exception as e:
        logger.error("Fatal error: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
