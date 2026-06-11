#!/usr/bin/env python3
from __future__ import annotations

"""
StoryLedger Dashboard Server.

Serves dashboard.html and exposes one isolated progress directory as JSON APIs.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock
from typing import Callable, Optional
from urllib.parse import parse_qs, urlparse

from storyledger.config import Config
from storyledger.pipeline.state_manager import StateManager, progress_dir_for_input

DEFAULT_PORT = 27788
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PROGRESS_DIR = ".progress"
DASHBOARD_FILE = Path(__file__).parent / "dashboard.html"
NO_SELECTED_RUN = "__no_input_selected__"


def resolve_progress_dir(progress_arg: str, input_file: Optional[str] = None) -> Path:
    base = Path(progress_arg).resolve()
    if input_file:
        return progress_dir_for_input(str(base), input_file).resolve()

    candidates = sorted(
        base.glob("*/*/checkpoint.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0].parent

    if base == Path(DEFAULT_PROGRESS_DIR).resolve():
        return base / NO_SELECTED_RUN

    return base


def _to_int(value: object, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class DashboardHandler(BaseHTTPRequestHandler):
    progress_root: Path = Path(DEFAULT_PROGRESS_DIR)
    progress_dir: Path = Path(DEFAULT_PROGRESS_DIR)
    _cache: dict[tuple, tuple[tuple, object]] = {}
    _cache_lock = RLock()
    _cache_max_entries = 128

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        path = parsed.path.rstrip("/")

        if path in ("", "/"):
            self._serve_file(DASHBOARD_FILE, "text/html; charset=utf-8")
        elif path == "/api/runs":
            self._json(self._list_runs())
        elif path == "/api/progress":
            self._json(self._get_progress(self._progress_dir_from_query(query)))
        elif path == "/api/story_state":
            self._json(self._get_story_state(self._progress_dir_from_query(query)))
        elif path == "/api/chunks":
            self._json(self._page_items(self._list_chunks(self._progress_dir_from_query(query)), query))
        elif path == "/api/chunk":
            idx = query.get("idx", [None])[0]
            self._json(self._get_chunk(self._progress_dir_from_query(query), idx))
        elif path == "/api/batches":
            self._json(self._page_items(self._list_batches(self._progress_dir_from_query(query)), query))
        elif path == "/api/batch":
            idx = query.get("idx", [None])[0]
            self._json(self._get_batch(self._progress_dir_from_query(query), idx))
        elif path == "/api/deltas":
            self._json(self._page_items(self._list_deltas(self._progress_dir_from_query(query)), query))
        elif path == "/api/delta":
            idx = query.get("idx", [None])[0]
            self._json(self._get_delta(self._progress_dir_from_query(query), idx))
        else:
            self._not_found()

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_common_headers()
        self.end_headers()

    @classmethod
    def _cached_value(
        cls,
        key: tuple,
        paths: list[Path],
        builder: Callable[[], object],
    ) -> object:
        signature = cls._file_signature(paths)
        with cls._cache_lock:
            cached = cls._cache.get(key)
            if cached and cached[0] == signature:
                return cached[1]

        value = builder()
        with cls._cache_lock:
            cls._cache[key] = (signature, value)
            while len(cls._cache) > cls._cache_max_entries:
                cls._cache.pop(next(iter(cls._cache)))
        return value

    @staticmethod
    def _file_signature(paths: list[Path]) -> tuple:
        tokens = []
        for path in sorted({Path(p) for p in paths}, key=lambda p: str(p)):
            try:
                stat = path.stat()
                tokens.append((str(path), stat.st_mtime_ns, stat.st_size))
            except OSError:
                tokens.append((str(path), None, None))
        return tuple(tokens)

    @staticmethod
    def _cache_key(name: str, progress_dir: Path) -> tuple:
        return name, str(progress_dir.resolve())

    @staticmethod
    def _progress_paths(
        progress_dir: Path,
        *patterns: str,
        extra_paths: list[Path] | None = None,
    ) -> list[Path]:
        paths = [progress_dir / "checkpoint.json"]
        for pattern in patterns:
            paths.extend(progress_dir.glob(pattern))
        if extra_paths:
            paths.extend(extra_paths)
        return paths

    @staticmethod
    def _page_options(query: dict) -> tuple[int | None, int, str]:
        raw_limit = query.get("limit", [None])[0]
        raw_offset = query.get("offset", [0])[0]
        search = str(query.get("q", [""])[0] or "").strip().lower()
        offset = max(0, _to_int(raw_offset, 0))
        if raw_limit is None and not search and "offset" not in query:
            return None, offset, search
        limit = min(500, max(1, _to_int(raw_limit, 100)))
        return limit, offset, search

    @classmethod
    def _page_items(cls, items: list, query: dict) -> object:
        limit, offset, search = cls._page_options(query)
        filtered = items
        if search:
            filtered = [
                item for item in items
                if search in json.dumps(item, ensure_ascii=False).lower()
            ]
        if limit is None:
            return filtered
        total = len(filtered)
        return {
            "items": filtered[offset:offset + limit],
            "total": total,
            "offset": offset,
            "limit": limit,
        }

    @staticmethod
    def _chunking_settings() -> tuple[int, int]:
        try:
            config = Config("config.yaml")
            batch_size = int(getattr(config.chunking, "batch_size", 5) or 5)
            state_size = int(getattr(config.chunking, "state_update_batch_size", 5) or 5)
            return max(1, batch_size), max(1, state_size)
        except Exception:
            return 5, 5

    @classmethod
    def _build_progress_maps(cls, progress_dir: Path) -> tuple[dict[int, int], dict[int, int]]:
        chunk_batch_map: dict[int, int] = {}
        batch_state_update_map: dict[int, int] = {}

        for path in sorted(progress_dir.glob("batches/batch_*.json")):
            try:
                data = cls._read_json(path)
            except Exception:
                continue
            batch_index = data.get("batch_index")
            if not isinstance(batch_index, int):
                batch_index = cls._index_from_filename(path)
            if batch_index is None:
                continue
            for chunk_index in cls._indices_from_range(data.get("chunk_range")):
                chunk_batch_map[chunk_index] = batch_index

        for path in sorted(progress_dir.glob("state_deltas/delta_*.json")):
            try:
                data = cls._read_json(path)
            except Exception:
                continue
            state_update_index = data.get("state_update_index")
            if not isinstance(state_update_index, int):
                state_update_index = cls._index_from_filename(path)
            if state_update_index is None:
                continue
            for batch_index in cls._indices_from_range(data.get("batch_range")):
                batch_state_update_map[batch_index] = state_update_index

        return chunk_batch_map, batch_state_update_map

    @staticmethod
    def _indices_from_range(value: object) -> list[int]:
        if not isinstance(value, dict):
            return []
        start = value.get("start")
        end = value.get("end")
        if not isinstance(start, int) or not isinstance(end, int) or end < start:
            return []
        return list(range(start, end + 1))

    @classmethod
    def _json_file_indices(cls, paths: list[Path], index_field: str) -> set[int]:
        indices: set[int] = set()
        for path in paths:
            try:
                data = cls._read_json(path)
            except Exception:
                data = {}
            index = data.get(index_field)
            if not isinstance(index, int):
                index = cls._index_from_filename(path)
            if index is not None:
                indices.add(index)
        return indices

    def _progress_dir_from_query(self, query: dict) -> Path:
        run = query.get("run", [None])[0]
        if not run:
            return self.progress_dir

        rel = Path(run.replace("\\", "/"))
        if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
            return self.progress_dir / "__invalid_run__"

        root = self.progress_root.resolve()
        path = (root / rel).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            return self.progress_dir / "__invalid_run__"
        return path

    def _list_runs(self) -> dict:
        root = self.progress_root.resolve()
        paths = list(root.glob("*/*/checkpoint.json"))
        paths.append(root / "checkpoint.json")
        return self._cached_value(("runs", str(root)), paths, self._list_runs_uncached)

    def _list_runs_uncached(self) -> dict:
        root = self.progress_root.resolve()
        checkpoint_paths = sorted(
            root.glob("*/*/checkpoint.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        runs = []
        for checkpoint_path in checkpoint_paths:
            run_dir = checkpoint_path.parent
            cp = self._read_json(checkpoint_path)
            try:
                run_id = run_dir.relative_to(root).as_posix()
            except ValueError:
                continue
            runs.append(self._run_info(run_id, run_dir, cp))

        direct_checkpoint = root / "checkpoint.json"
        if direct_checkpoint.exists() and not runs:
            runs.append(self._run_info("", root, self._read_json(direct_checkpoint)))

        try:
            selected_run = self.progress_dir.resolve().relative_to(root).as_posix()
        except ValueError:
            selected_run = runs[0]["id"] if runs else ""
        if selected_run == ".":
            selected_run = ""
        if (
            selected_run
            and selected_run != NO_SELECTED_RUN
            and not any(run["id"] == selected_run for run in runs)
        ):
            runs.insert(0, self._run_info(selected_run, self.progress_dir, {}))

        return {
            "progress_root": str(root),
            "selected_run": selected_run,
            "runs": runs,
        }

    @staticmethod
    def _run_info(run_id: str, run_dir: Path, checkpoint: dict) -> dict:
        if run_id:
            parts = Path(run_id).parts
            title = parts[-2] if len(parts) >= 2 else run_dir.name
            ext = parts[-1] if len(parts) >= 2 else ""
            label = f"{title}.{ext}" if ext and ext != "no_ext" else title
        else:
            label = run_dir.name
        return {
            "id": run_id,
            "label": label,
            "path": str(run_dir),
            "total_chunks": checkpoint.get("total_chunks", 0),
            "done_chunks": len(checkpoint.get("processed_chunks", [])),
            "done_batch_summaries": len(checkpoint.get("processed_batch_summaries", [])),
            "done_state_updates": len(checkpoint.get("processed_state_updates", [])),
        }

    def _get_progress(self, progress_dir: Path) -> dict:
        paths = self._progress_paths(
            progress_dir,
            "chunks/chunk_*.json",
            "batches/batch_*.json",
            "state_deltas/delta_*.json",
            extra_paths=[Path("config.yaml")],
        )
        return self._cached_value(
            self._cache_key("progress", progress_dir),
            paths,
            lambda: self._get_progress_uncached(progress_dir),
        )

    def _get_progress_uncached(self, progress_dir: Path) -> dict:
        cp_path = progress_dir / "checkpoint.json"
        if not cp_path.exists():
            return {"error": "No checkpoint found", "exists": False}

        cp = self._read_json(cp_path)
        batch_size, state_update_batch_size = self._chunking_settings()
        total_chunks = cp.get("total_chunks", 0)
        chunk_files = sorted(progress_dir.glob("chunks/chunk_*.json"))
        batch_files = sorted(progress_dir.glob("batches/batch_*.json"))
        delta_files = sorted(progress_dir.glob("state_deltas/delta_*.json"))
        _, batch_state_update_map = self._build_progress_maps(progress_dir)
        processed_chunks = cp.get("processed_chunks", [])
        processed_batch_summaries = cp.get("processed_batch_summaries", [])
        processed_state_updates = cp.get("processed_state_updates", [])
        batch_indices = set(processed_batch_summaries) | self._json_file_indices(
            batch_files,
            "batch_index",
        )
        state_update_indices = set(processed_state_updates) | self._json_file_indices(
            delta_files,
            "state_update_index",
        )
        remaining_chunks = max(0, total_chunks - len(processed_chunks))
        estimated_future_batches = (
            (remaining_chunks + batch_size - 1) // batch_size if remaining_chunks else 0
        )
        merged_batch_indices = {
            batch_index
            for batch_index, state_update_index in batch_state_update_map.items()
            if state_update_index in set(processed_state_updates)
        }
        pending_state_batches = [
            index
            for index in processed_batch_summaries
            if index not in merged_batch_indices
        ]
        estimated_future_state_updates = (
            (
                len(pending_state_batches)
                + estimated_future_batches
                + state_update_batch_size
                - 1
            ) // state_update_batch_size
            if pending_state_batches or estimated_future_batches
            else 0
        )
        total_batches = len(batch_indices) + estimated_future_batches
        total_state_updates = len(state_update_indices) + estimated_future_state_updates
        batch_parse_errors = self._parse_error_indices(batch_files, "batch_index")
        state_delta_parse_errors = self._parse_error_indices(
            delta_files,
            "state_update_index",
        )
        processed_state_update_indices = sorted(processed_state_updates)
        state_update_gap = self._first_gap_before_later_done(processed_state_update_indices)
        blocked_candidates = batch_parse_errors + state_delta_parse_errors
        if state_update_gap is not None:
            blocked_candidates.append(state_update_gap)
        state_update_blocked_at = min(blocked_candidates) if blocked_candidates else None

        return {
            "exists": True,
            "progress_dir": str(progress_dir),
            "total_chunks": total_chunks,
            "batch_size": batch_size,
            "state_update_batch_size": state_update_batch_size,
            "total_batches": total_batches,
            "total_state_updates": total_state_updates,
            "done_chunks": len(processed_chunks),
            "done_batch_summaries": len(processed_batch_summaries),
            "done_state_updates": len(processed_state_updates),
            "chunk_files": len(chunk_files),
            "batch_files": len(batch_files),
            "state_delta_files": len(delta_files),
            "state_update_blocked_at": state_update_blocked_at,
        }

    def _get_story_state(self, progress_dir: Path) -> dict:
        return self._cached_value(
            self._cache_key("story_state", progress_dir),
            [progress_dir / "story_state.json"],
            lambda: self._get_story_state_uncached(progress_dir),
        )

    def _get_story_state_uncached(self, progress_dir: Path) -> dict:
        path = progress_dir / "story_state.json"
        if not path.exists():
            return {"error": "story_state.json not found"}
        return StateManager._normalize_story_state(self._read_json(path))

    def _list_chunks(self, progress_dir: Path) -> list:
        paths = self._progress_paths(
            progress_dir,
            "batches/batch_*.json",
            "state_deltas/delta_*.json",
        )
        return self._cached_value(
            self._cache_key("chunks", progress_dir),
            paths,
            lambda: self._list_chunks_uncached(progress_dir),
        )

    def _list_chunks_uncached(self, progress_dir: Path) -> list:
        cp_path = progress_dir / "checkpoint.json"
        if not cp_path.exists():
            return []
        cp = self._read_json(cp_path)
        chunk_batch_map, batch_state_update_map = self._build_progress_maps(progress_dir)
        done_chunks = set(cp.get("processed_chunks", []))
        done_batches = set(cp.get("processed_batch_summaries", []))
        done_states = set(cp.get("processed_state_updates", []))
        total_chunks = cp.get("total_chunks", 0)
        result = []
        for index in range(total_chunks):
            batch_index = chunk_batch_map.get(index)
            state_update_index = (
                batch_state_update_map.get(batch_index)
                if batch_index is not None
                else None
            )
            result.append({
                "index": index,
                "batch_index": batch_index,
                "state_update_index": state_update_index,
                "done": index in done_chunks,
                "batch_done": batch_index in done_batches if batch_index is not None else False,
                "state_done": state_update_index in done_states if state_update_index is not None else False,
            })
        return result

    def _get_chunk(self, progress_dir: Path, idx) -> dict:
        if idx is None:
            return {"error": "idx required"}
        path = progress_dir / "chunks" / f"chunk_{int(idx):05d}.json"
        if not path.exists():
            return {
                "error": (
                    f"chunk {idx} has no per-chunk summary in the current pipeline"
                )
            }
        return self._read_json(path)

    def _list_batches(self, progress_dir: Path) -> list:
        paths = self._progress_paths(
            progress_dir,
            "batches/batch_*.json",
            "state_deltas/delta_*.json",
        )
        return self._cached_value(
            self._cache_key("batches", progress_dir),
            paths,
            lambda: self._list_batches_uncached(progress_dir),
        )

    def _list_batches_uncached(self, progress_dir: Path) -> list:
        result = []
        cp_path = progress_dir / "checkpoint.json"
        cp = self._read_json(cp_path) if cp_path.exists() else {}
        _, batch_state_update_map = self._build_progress_maps(progress_dir)
        done_state_updates = set(cp.get("processed_state_updates", []))
        for path in sorted(progress_dir.glob("batches/batch_*.json")):
            data = self._read_json(path)
            preview = str(data.get("summary") or "").strip()
            batch_index = data.get("batch_index", "?")
            state_update_index = (
                batch_state_update_map.get(batch_index)
                if isinstance(batch_index, int)
                else None
            )
            discarded_filler = data.get("discarded_filler", "")
            result.append({
                "index": batch_index,
                "state_update_index": state_update_index,
                "schema_version": data.get("schema_version"),
                "summary_preview": preview,
                "discarded_filler": discarded_filler,
                "model_id": self._llm_model_id(data),
                "event_count": len(data.get("key_events", [])),
                "char_count": len(data.get("character_state_changes", [])),
                "parse_error": bool(data.get("_parse_error")),
                "parse_error_message": data.get("_parse_error_message", ""),
                "state_update_done": state_update_index in done_state_updates,
                "file": path.name,
            })
        return result

    def _get_batch(self, progress_dir: Path, idx) -> dict:
        if idx is None:
            return {"error": "idx required"}
        path = progress_dir / "batches" / f"batch_{int(idx):04d}.json"
        if not path.exists():
            return {"error": f"batch {idx} not found"}
        return self._read_json(path)

    def _list_deltas(self, progress_dir: Path) -> list:
        paths = self._progress_paths(progress_dir, "state_deltas/delta_*.json")
        return self._cached_value(
            self._cache_key("deltas", progress_dir),
            paths,
            lambda: self._list_deltas_uncached(progress_dir),
        )

    def _list_deltas_uncached(self, progress_dir: Path) -> list:
        result = []
        cp_path = progress_dir / "checkpoint.json"
        cp = self._read_json(cp_path) if cp_path.exists() else {}
        done_state_updates = set(cp.get("processed_state_updates", []))
        for path in sorted(progress_dir.glob("state_deltas/delta_*.json")):
            data = self._read_json(path)
            state_update_index = data.get("state_update_index")
            if not isinstance(state_update_index, int):
                state_update_index = self._index_from_filename(path)
            batch_range = data.get("batch_range", {})
            preview = str(data.get("main_plot_append") or "").strip()
            result.append({
                "index": state_update_index,
                "batch_range": batch_range,
                "main_plot_preview": preview,
                "model_id": self._llm_model_id(data),
                "timeline_count": len(data.get("timeline_append", [])),
                "character_count": len(data.get("upsert_characters", {}) or {}),
                "open_thread_count": len(data.get("foreshadowing_open_append", [])),
                "resolve_thread_count": len(data.get("foreshadowing_resolve", [])),
                "parse_error": bool(data.get("_parse_error")),
                "parse_error_message": data.get("_parse_error_message", ""),
                "state_update_done": state_update_index in done_state_updates
                if state_update_index is not None
                else False,
                "file": path.name,
            })
        return result

    def _get_delta(self, progress_dir: Path, idx) -> dict:
        if idx is None:
            return {"error": "idx required"}
        path = progress_dir / "state_deltas" / f"delta_{int(idx):04d}.json"
        if not path.exists():
            return {"error": f"delta {idx} not found"}
        return self._read_json(path)

    def _json(self, data):
        body = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_common_headers()
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, path: Path, content_type: str):
        if not path.exists():
            self._not_found()
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._send_common_headers()
        self.end_headers()
        self.wfile.write(body)

    def _not_found(self):
        self.send_response(404)
        self._send_common_headers()
        self.end_headers()

    def _send_common_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    @staticmethod
    def _read_json(path: Path) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _llm_model_id(data: dict) -> str:
        llm = data.get("_llm", {})
        if not isinstance(llm, dict):
            return ""
        model_id = str(llm.get("model_id") or "").strip()
        if model_id:
            return model_id
        provider = str(llm.get("provider") or "").strip()
        model = str(llm.get("model") or "").strip()
        return f"{provider}/{model}" if provider and model else model

    @classmethod
    def _parse_error_indices(cls, paths: list, index_field: str) -> list:
        result = []
        for path in paths:
            try:
                data = cls._read_json(path)
            except Exception:
                continue
            if not data.get("_parse_error"):
                continue
            index = data.get(index_field)
            if isinstance(index, int):
                result.append(index)
                continue
            parsed = cls._index_from_filename(path)
            if parsed is not None:
                result.append(parsed)
        return sorted(set(result))

    @staticmethod
    def _first_gap_before_later_done(done_indices: list) -> Optional[int]:
        if not done_indices:
            return None
        done = set(done_indices)
        for index in range(max(done_indices) + 1):
            if index not in done:
                return index
        return None

    @staticmethod
    def _index_from_filename(path: Path) -> Optional[int]:
        digits = path.stem.rsplit("_", 1)[-1]
        if not digits.isdigit():
            return None
        return int(digits)


def main():
    parser = argparse.ArgumentParser(description="StoryLedger Dashboard Server")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--progress", default=DEFAULT_PROGRESS_DIR)
    parser.add_argument("--input", default=None)
    args = parser.parse_args()

    progress_dir = resolve_progress_dir(args.progress, args.input)
    if not progress_dir.exists():
        print(f"Warning: progress directory not found: {progress_dir}")

    DashboardHandler.progress_root = Path(args.progress).resolve()
    DashboardHandler.progress_dir = progress_dir

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    public_host = "localhost" if args.host in ("", "0.0.0.0", "::") else args.host
    print(f"StoryLedger Dashboard -> http://{public_host}:{args.port}")
    print(f"Bind address          -> {args.host}:{args.port}")
    print(f"Progress dir          -> {progress_dir}")
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
