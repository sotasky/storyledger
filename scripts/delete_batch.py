#!/usr/bin/env python3
from __future__ import annotations

"""
Delete batch summaries from a given batch index onward.

This is a repair tool for bad generated summaries. It deletes:
- batches/batch_XXXX.json where batch_index >= START_BATCH
- state_deltas/delta_XXXX.json whose batch_range overlaps START_BATCH onward

It also updates checkpoint.json:
- removes processed_batch_summaries >= START_BATCH
- removes processed_state_updates whose delta files were deleted
- removes processed_chunks covered by deleted batch chunk_range values

story_state.json is intentionally left untouched.
"""

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from storyledger.config import Config
from storyledger.pipeline.state_manager import progress_dir_for_input


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def index_from_filename(path: Path) -> Optional[int]:
    digits = path.stem.rsplit("_", 1)[-1]
    if not digits.isdigit():
        return None
    return int(digits)


def range_bounds(value: object) -> Optional[tuple[int, int]]:
    if not isinstance(value, dict):
        return None
    start = value.get("start")
    end = value.get("end")
    if not isinstance(start, int) or not isinstance(end, int) or end < start:
        return None
    return start, end


def indices_from_bounds(bounds: Optional[tuple[int, int]]) -> set[int]:
    if bounds is None:
        return set()
    start, end = bounds
    return set(range(start, end + 1))


def resolve_progress_dir(args: argparse.Namespace) -> Path:
    if args.progress_dir:
        return Path(args.progress_dir).resolve()

    config = Config(args.config)
    input_file = args.input or config.input.file
    return progress_dir_for_input(config.progress.dir, input_file).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Delete batch summaries from START_BATCH onward."
    )
    parser.add_argument(
        "start_batch",
        type=int,
        help="Delete batch summaries with index >= START_BATCH.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml when --progress-dir is not provided.",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Override input file when deriving progress dir from config.",
    )
    parser.add_argument(
        "--progress-dir",
        default=None,
        help="Progress directory to edit, e.g. .progress/雪中悍刀行/txt.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be deleted without changing files.",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not create a checkpoint.json backup before writing.",
    )
    args = parser.parse_args()

    if args.start_batch < 0:
        raise SystemExit("START_BATCH must be >= 0")

    progress_dir = resolve_progress_dir(args)
    checkpoint_path = progress_dir / "checkpoint.json"
    batches_dir = progress_dir / "batches"
    deltas_dir = progress_dir / "state_deltas"

    if not checkpoint_path.exists():
        raise SystemExit(f"checkpoint.json not found: {checkpoint_path}")

    checkpoint = read_json(checkpoint_path)
    batch_paths_to_delete: list[Path] = []
    state_delta_paths_to_delete: list[Path] = []
    deleted_batch_indices: set[int] = set()
    deleted_state_update_indices: set[int] = set()
    chunks_to_unmark: set[int] = set()
    warnings: list[str] = []

    for path in sorted(batches_dir.glob("batch_*.json")):
        batch_index = index_from_filename(path)
        if batch_index is None or batch_index < args.start_batch:
            continue

        batch_paths_to_delete.append(path)
        deleted_batch_indices.add(batch_index)
        try:
            batch = read_json(path)
        except Exception as exc:
            warnings.append(f"Could not read {path.name}: {exc}")
            continue

        bounds = range_bounds(batch.get("chunk_range"))
        if bounds is None:
            warnings.append(f"{path.name} has no valid chunk_range; chunks not unmarked")
            continue
        chunks_to_unmark.update(indices_from_bounds(bounds))

    for path in sorted(deltas_dir.glob("delta_*.json")):
        try:
            delta = read_json(path)
        except Exception as exc:
            warnings.append(f"Could not read {path.name}: {exc}")
            continue

        bounds = range_bounds(delta.get("batch_range"))
        if bounds is None:
            legacy_batch_index = delta.get("batch_index")
            if isinstance(legacy_batch_index, int) and legacy_batch_index >= args.start_batch:
                bounds = (legacy_batch_index, legacy_batch_index)
            else:
                warnings.append(f"{path.name} has no valid batch_range; left unchanged")
                continue

        _, end = bounds
        if end < args.start_batch:
            continue

        state_delta_paths_to_delete.append(path)
        state_update_index = delta.get("state_update_index")
        if not isinstance(state_update_index, int):
            state_update_index = index_from_filename(path)
        if state_update_index is not None:
            deleted_state_update_indices.add(state_update_index)

    processed_chunks = checkpoint.get("processed_chunks", [])
    processed_batches = checkpoint.get("processed_batch_summaries", [])
    processed_states = checkpoint.get("processed_state_updates", [])

    new_checkpoint = dict(checkpoint)
    new_checkpoint["processed_chunks"] = sorted(
        index for index in processed_chunks if index not in chunks_to_unmark
    )
    new_checkpoint["processed_batch_summaries"] = sorted(
        index for index in processed_batches if index < args.start_batch
    )
    new_checkpoint["processed_state_updates"] = sorted(
        index for index in processed_states if index not in deleted_state_update_indices
    )

    print(f"Progress dir: {progress_dir}")
    print(f"Delete batches: {len(batch_paths_to_delete)}")
    if batch_paths_to_delete:
        first = min(deleted_batch_indices)
        last = max(deleted_batch_indices)
        print(f"  batch range: {first}-{last}")
    print(f"Delete state deltas: {len(state_delta_paths_to_delete)}")
    if deleted_state_update_indices:
        first = min(deleted_state_update_indices)
        last = max(deleted_state_update_indices)
        print(f"  state update range: {first}-{last}")
    print(f"Unmark chunks: {len(chunks_to_unmark)}")
    if chunks_to_unmark:
        print(f"  chunk range: {min(chunks_to_unmark)}-{max(chunks_to_unmark)}")

    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"  - {warning}")

    if args.dry_run:
        print("\nDry run only; no files changed.")
        return 0

    if not args.no_backup:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = checkpoint_path.with_name(
            f"{checkpoint_path.name}.bak_delete_batch_{args.start_batch}_{stamp}"
        )
        shutil.copy2(checkpoint_path, backup_path)
        print(f"Checkpoint backup: {backup_path}")

    for path in batch_paths_to_delete:
        path.unlink()
    for path in state_delta_paths_to_delete:
        path.unlink()
    write_json(checkpoint_path, new_checkpoint)

    print("Done. story_state.json was not changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
