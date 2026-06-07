#!/usr/bin/env python3
"""
StoryLedger Dashboard Server.

Serves dashboard.html and exposes one isolated progress directory as JSON APIs.

Usage:
    python server.py --input story_storage/novel.txt
    python server.py --progress .progress/novel/txt
    python server.py --progress .progress    # selects the latest nested run
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from storyledger.pipeline.state_manager import progress_dir_for_input

DEFAULT_PORT = 27788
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


class DashboardHandler(BaseHTTPRequestHandler):
    progress_root: Path = Path(DEFAULT_PROGRESS_DIR)
    progress_dir: Path = Path(DEFAULT_PROGRESS_DIR)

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
            progress_dir = self._progress_dir_from_query(query)
            self._json(self._get_progress(progress_dir))
        elif path == "/api/story_state":
            progress_dir = self._progress_dir_from_query(query)
            self._json(self._get_story_state(progress_dir))
        elif path == "/api/chunks":
            progress_dir = self._progress_dir_from_query(query)
            self._json(self._list_chunks(progress_dir))
        elif path == "/api/chunk":
            progress_dir = self._progress_dir_from_query(query)
            idx = query.get("idx", [None])[0]
            self._json(self._get_chunk(progress_dir, idx))
        elif path == "/api/batches":
            progress_dir = self._progress_dir_from_query(query)
            self._json(self._list_batches(progress_dir))
        elif path == "/api/batch":
            progress_dir = self._progress_dir_from_query(query)
            idx = query.get("idx", [None])[0]
            self._json(self._get_batch(progress_dir, idx))
        else:
            self._not_found()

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
        cp_path = progress_dir / "checkpoint.json"
        if not cp_path.exists():
            return {"error": "No checkpoint found", "exists": False}

        cp = self._read_json(cp_path)
        chunk_files = sorted(progress_dir.glob("chunks/chunk_*.json"))
        batch_files = sorted(progress_dir.glob("batches/batch_*.json"))
        delta_files = sorted(progress_dir.glob("state_deltas/delta_*.json"))
        batch_parse_errors = self._parse_error_indices(batch_files, "batch_index")
        state_delta_parse_errors = self._parse_error_indices(delta_files, "batch_index")
        processed_state_updates = sorted(cp.get("processed_state_updates", []))
        state_update_gap = self._first_gap_before_later_done(processed_state_updates)
        blocked_candidates = batch_parse_errors + state_delta_parse_errors
        if state_update_gap is not None:
            blocked_candidates.append(state_update_gap)
        state_update_blocked_at = min(blocked_candidates) if blocked_candidates else None

        return {
            "exists": True,
            "progress_dir": str(progress_dir),
            "total_chunks": cp.get("total_chunks", 0),
            "done_chunks": len(cp.get("processed_chunks", [])),
            "done_batch_summaries": len(cp.get("processed_batch_summaries", [])),
            "done_state_updates": len(cp.get("processed_state_updates", [])),
            "chunk_files": len(chunk_files),
            "batch_files": len(batch_files),
            "state_delta_files": len(delta_files),
            "processed_chunks": cp.get("processed_chunks", []),
            "processed_batch_summaries": cp.get("processed_batch_summaries", []),
            "processed_state_updates": cp.get("processed_state_updates", []),
            "batch_parse_errors": batch_parse_errors,
            "state_delta_parse_errors": state_delta_parse_errors,
            "state_update_gap": state_update_gap,
            "state_update_blocked_at": state_update_blocked_at,
        }

    def _get_story_state(self, progress_dir: Path) -> dict:
        path = progress_dir / "story_state.json"
        if not path.exists():
            return {"error": "story_state.json not found"}
        return self._read_json(path)

    def _list_chunks(self, progress_dir: Path) -> list:
        result = []
        for path in sorted(progress_dir.glob("chunks/chunk_*.json")):
            data = self._read_json(path)
            result.append({
                "index": data.get("chunk_index", "?"),
                "schema_version": data.get("schema_version"),
                "chapter": data.get("chapter_hint", ""),
                "plot_count": len(data.get("plot_points", [])),
                "event_count": len(data.get("events", [])),
                "char_count": len(data.get("characters", [])),
                "entity_count": len(data.get("entities", [])),
                "file": path.name,
            })
        return result

    def _get_chunk(self, progress_dir: Path, idx) -> dict:
        if idx is None:
            return {"error": "idx required"}
        path = progress_dir / "chunks" / f"chunk_{int(idx):05d}.json"
        if not path.exists():
            return {"error": f"chunk {idx} not found"}
        return self._read_json(path)

    def _list_batches(self, progress_dir: Path) -> list:
        result = []
        cp_path = progress_dir / "checkpoint.json"
        cp = self._read_json(cp_path) if cp_path.exists() else {}
        done_state_updates = set(cp.get("processed_state_updates", []))
        for path in sorted(progress_dir.glob("batches/batch_*.json")):
            data = self._read_json(path)
            plot_core = data.get("plot_core", [])
            preview = "；".join(
                item.get("summary", "")
                for item in plot_core
                if isinstance(item, dict)
            )
            state_changes = data.get("state_changes", {}) or {}
            result.append({
                "index": data.get("batch_index", "?"),
                "schema_version": data.get("schema_version"),
                "plot_core_preview": preview,
                "event_count": len(data.get("key_events", [])),
                "char_count": len(state_changes.get("characters", [])),
                "relation_count": len(state_changes.get("relations", [])),
                "faction_count": len(state_changes.get("factions", [])),
                "parse_error": bool(data.get("_parse_error")),
                "parse_error_message": data.get("_parse_error_message", ""),
                "state_update_done": data.get("batch_index") in done_state_updates,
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

    def _json(self, data):
        body = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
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
        self.end_headers()
        self.wfile.write(body)

    def _not_found(self):
        self.send_response(404)
        self.end_headers()

    @staticmethod
    def _read_json(path: Path) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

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
        for i in range(max(done_indices) + 1):
            if i not in done:
                return i
        return None

    @staticmethod
    def _index_from_filename(path: Path) -> Optional[int]:
        digits = path.stem.rsplit("_", 1)[-1]
        if not digits.isdigit():
            return None
        return int(digits)


def main():
    parser = argparse.ArgumentParser(description="StoryLedger Dashboard Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--progress", default=DEFAULT_PROGRESS_DIR)
    parser.add_argument("--input", default=None)
    args = parser.parse_args()

    progress_dir = resolve_progress_dir(args.progress, args.input)
    if not progress_dir.exists():
        print(f"Warning: progress directory not found: {progress_dir}")

    DashboardHandler.progress_root = Path(args.progress).resolve()
    DashboardHandler.progress_dir = progress_dir

    server = HTTPServer(("localhost", args.port), DashboardHandler)
    print(f"StoryLedger Dashboard -> http://localhost:{args.port}")
    print(f"Progress dir          -> {progress_dir}")
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
