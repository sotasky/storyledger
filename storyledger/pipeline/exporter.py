from __future__ import annotations

"""
Exporter for StoryLedger.

Converts the current Story State into JSON and a readable Markdown report.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class Exporter:
    def __init__(self, output_dir: str, formats: list[str]):
        self._dir = Path(output_dir)
        start = time.perf_counter()
        logger.debug("Disk mkdir start | path=%s", self._dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        logger.debug(
            "Disk mkdir end | path=%s elapsed=%.3fs",
            self._dir,
            time.perf_counter() - start,
        )
        self._formats = formats

    def export(self, story_state: dict, source_file: str = ""):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        exported = []

        if "json" in self._formats:
            path = self._dir / f"story_state_{ts}.json"
            self._write_json(path, story_state)
            exported.append(str(path))
            logger.info(f"JSON exported: {path}")

        if "markdown" in self._formats:
            path = self._dir / f"story_report_{ts}.md"
            self._write_text(path, self._render_markdown(story_state, source_file))
            exported.append(str(path))
            logger.info(f"Markdown exported: {path}")

        return exported

    @staticmethod
    def _write_json(path: Path, data: dict):
        start = time.perf_counter()
        logger.debug("Disk write start | path=%s", path)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            logger.debug(
                "Disk write failed | path=%s elapsed=%.3fs",
                path,
                time.perf_counter() - start,
                exc_info=True,
            )
            raise
        logger.debug(
            "Disk write end | path=%s elapsed=%.3fs",
            path,
            time.perf_counter() - start,
        )

    @staticmethod
    def _write_text(path: Path, text: str):
        start = time.perf_counter()
        logger.debug("Disk write start | path=%s chars=%s", path, len(text))
        try:
            path.write_text(text, encoding="utf-8")
        except Exception:
            logger.debug(
                "Disk write failed | path=%s elapsed=%.3fs",
                path,
                time.perf_counter() - start,
                exc_info=True,
            )
            raise
        logger.debug(
            "Disk write end | path=%s elapsed=%.3fs",
            path,
            time.perf_counter() - start,
        )

    @staticmethod
    def _join(values) -> str:
        if not values:
            return ""
        if isinstance(values, list):
            return "、".join(str(v) for v in values if v)
        return str(values)

    @staticmethod
    def _source_text(item: dict) -> str:
        source_chunks = item.get("source_chunks")
        if isinstance(source_chunks, list) and source_chunks:
            return "chunks " + ", ".join(str(chunk) for chunk in source_chunks)
        source = item.get("source")
        if not isinstance(source, dict):
            return ""
        parts = []
        if source.get("batch_index") is not None:
            parts.append(f"batch {source.get('batch_index')}")
        if source.get("chunk_index") is not None:
            parts.append(f"chunk {source.get('chunk_index')}")
        if source.get("sequence_in_chunk") is not None:
            parts.append(f"seq {source.get('sequence_in_chunk')}")
        return ", ".join(parts)

    def _render_markdown(self, s: dict, source_file: str) -> str:
        lines = []
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        lines += [
            "# StoryLedger 故事分析报告",
            "",
            f"> 生成时间：{ts}  ",
            f"> 来源文件：{source_file or '未知'}  ",
            f"> Schema：v{s.get('schema_version', 1)}",
            "",
            "---",
            "",
        ]

        lines += ["## 主线剧情", ""]
        lines.append(s.get("main_plot") or "（暂无）")
        lines += ["", "---", ""]

        lines += ["## 关键事件时间线", ""]
        timeline = s.get("timeline", [])
        if timeline:
            for item in timeline:
                if not isinstance(item, dict):
                    lines.append(f"- {item}")
                    continue
                event = item.get("event", "")
                meta = []
                source = self._source_text(item)
                if source:
                    meta.append(source)
                suffix = f" ({'; '.join(meta)})" if meta else ""
                lines.append(f"- **{event}**{suffix}")
                chars = self._join(item.get("characters", []))
                if chars:
                    lines.append(f"  - 相关人物：{chars}")
        else:
            lines.append("（暂无）")
        lines += ["", "---", ""]

        lines += ["## 人物状态", ""]
        characters = s.get("characters", {})
        if characters:
            for name, info in characters.items():
                info = info if isinstance(info, dict) else {}
                lines.append(f"### {name}")
                if info.get("status"):
                    lines.append(f"- 当前状态：{info['status']}")
                if info.get("development"):
                    lines.append(f"- 发展轨迹：{info['development']}")
                lines.append("")
        else:
            lines.append("（暂无）")
        lines += ["---", ""]

        lines += ["## 伏笔与回收", ""]
        fs = s.get("foreshadowing", {})
        open_items = fs.get("open", []) if isinstance(fs, dict) else []
        resolved_items = fs.get("resolved", []) if isinstance(fs, dict) else []
        if open_items:
            lines.append("### 未回收")
            for item in open_items:
                lines.append(f"- {item}")
            lines.append("")
        if resolved_items:
            lines.append("### 已回收")
            for item in resolved_items:
                lines.append(f"- {item}")
            lines.append("")
        if not open_items and not resolved_items:
            lines.append("（暂无）")
        lines += ["---", ""]

        lines += ["## 低价值内容压缩记录", ""]
        filler = s.get("filler_log", [])
        if filler:
            for i, entry in enumerate(filler, 1):
                lines.append(f"{i}. {entry}")
        else:
            lines.append("（暂无）")
        lines.append("")

        return "\n".join(lines)
