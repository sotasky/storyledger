#!/usr/bin/env python3
"""
StoryLedger Dashboard Server
Serves the dashboard UI and exposes .progress/ data as JSON API.

Usage:
    python server.py                    # default: port 27788, progress dir .progress/
    python server.py --port 8080
    python server.py --progress /path/to/.progress
"""

import argparse
import json
import os
import sys
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

DEFAULT_PORT = 27788
DEFAULT_PROGRESS_DIR = ".progress"
DASHBOARD_FILE = Path(__file__).parent / "dashboard.html"


class DashboardHandler(BaseHTTPRequestHandler):

    progress_dir: Path = Path(DEFAULT_PROGRESS_DIR)

    def log_message(self, fmt, *args):
        pass  # silence default request logs

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path in ("", "/"):
            self._serve_file(DASHBOARD_FILE, "text/html")
        elif path == "/api/progress":
            self._json(self._get_progress())
        elif path == "/api/story_state":
            self._json(self._get_story_state())
        elif path == "/api/chunks":
            self._json(self._list_chunks())
        elif path == "/api/chunk":
            qs = parse_qs(parsed.query)
            idx = qs.get("idx", [None])[0]
            self._json(self._get_chunk(idx))
        elif path == "/api/batches":
            self._json(self._list_batches())
        elif path == "/api/batch":
            qs = parse_qs(parsed.query)
            idx = qs.get("idx", [None])[0]
            self._json(self._get_batch(idx))
        else:
            self._not_found()

    # ── API handlers ──────────────────────────────────────────────────────────

    def _get_progress(self) -> dict:
        cp_path = self.progress_dir / "checkpoint.json"
        if not cp_path.exists():
            return {"error": "No checkpoint found", "exists": False}
        cp = self._read_json(cp_path)
        chunk_files  = sorted(self.progress_dir.glob("chunks/chunk_*.json"))
        batch_files  = sorted(self.progress_dir.glob("batches/batch_*.json"))
        return {
            "exists": True,
            "total_chunks": cp.get("total_chunks", 0),
            "done_chunks": len(cp.get("processed_chunks", [])),
            "done_batch_summaries": len(
                cp.get("processed_batch_summaries", cp.get("processed_batches", []))
            ),
            "done_state_updates": len(cp.get("processed_state_updates", [])),
            "chunk_files": len(chunk_files),
            "batch_files": len(batch_files),
            "processed_chunks": cp.get("processed_chunks", []),
            "processed_batch_summaries": cp.get(
                "processed_batch_summaries",
                cp.get("processed_batches", []),
            ),
            "processed_state_updates": cp.get("processed_state_updates", []),
            "processed_batches": cp.get("processed_batches", []),  # legacy
        }

    def _get_story_state(self) -> dict:
        p = self.progress_dir / "story_state.json"
        if not p.exists():
            return {"error": "story_state.json not found"}
        return self._read_json(p)

    def _list_chunks(self) -> list:
        files = sorted(self.progress_dir.glob("chunks/chunk_*.json"))
        result = []
        for f in files:
            d = self._read_json(f)
            result.append({
                "index": d.get("chunk_index", "?"),
                "chapter": d.get("chapter_hint", ""),
                "plot_count": len(d.get("plot_points", [])),
                "event_count": len(d.get("events", [])),
                "char_count": len(d.get("characters", [])),
                "file": f.name,
            })
        return result

    def _get_chunk(self, idx) -> dict:
        if idx is None:
            return {"error": "idx required"}
        p = self.progress_dir / "chunks" / f"chunk_{int(idx):05d}.json"
        if not p.exists():
            return {"error": f"chunk {idx} not found"}
        return self._read_json(p)

    def _list_batches(self) -> list:
        files = sorted(self.progress_dir.glob("batches/batch_*.json"))
        result = []
        for f in files:
            d = self._read_json(f)
            result.append({
                "index": d.get("batch_index", "?"),
                "plot_summary_preview": (d.get("plot_summary", "") or ""),
                "event_count": len(d.get("key_events", [])),
                "char_count": len(d.get("character_updates", [])),
                "file": f.name,
            })
        return result

    def _get_batch(self, idx) -> dict:
        if idx is None:
            return {"error": "idx required"}
        p = self.progress_dir / "batches" / f"batch_{int(idx):04d}.json"
        if not p.exists():
            return {"error": f"batch {idx} not found"}
        return self._read_json(p)

    # ── HTTP helpers ──────────────────────────────────────────────────────────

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


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="StoryLedger Dashboard Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--progress", default=DEFAULT_PROGRESS_DIR,
                        help="Path to .progress directory")
    args = parser.parse_args()

    progress_dir = Path(args.progress).resolve()
    if not progress_dir.exists():
        print(f"Warning: progress directory not found: {progress_dir}")

    DashboardHandler.progress_dir = progress_dir

    server = HTTPServer(("localhost", args.port), DashboardHandler)
    print(f"StoryLedger Dashboard → http://localhost:{args.port}")
    print(f"Progress dir          → {progress_dir}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
