from __future__ import annotations

"""
Exporter for StoryLedger.

Converts the current Story State into JSON and a readable Markdown report.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class Exporter:
    def __init__(self, output_dir: str, formats: list[str]):
        self._dir = Path(output_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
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
            path.write_text(self._render_markdown(story_state, source_file), encoding="utf-8")
            exported.append(str(path))
            logger.info(f"Markdown exported: {path}")

        return exported

    @staticmethod
    def _write_json(path: Path, data: dict):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _join(values) -> str:
        if not values:
            return ""
        if isinstance(values, list):
            return "、".join(str(v) for v in values if v)
        return str(values)

    @staticmethod
    def _source_text(item: dict) -> str:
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
                if item.get("event_type"):
                    meta.append(str(item["event_type"]))
                if item.get("importance") is not None:
                    meta.append(f"importance={item['importance']}")
                source = self._source_text(item)
                if source:
                    meta.append(source)
                suffix = f" ({'; '.join(meta)})" if meta else ""
                lines.append(f"- **{event}**{suffix}")
                chars = self._join(item.get("characters", []))
                if chars:
                    lines.append(f"  - 相关人物：{chars}")
                if item.get("significance"):
                    lines.append(f"  - 重要性：{item['significance']}")
                if item.get("evidence_quote"):
                    lines.append(f"  - 证据：{item['evidence_quote']}")
        else:
            lines.append("（暂无）")
        lines += ["", "---", ""]

        lines += ["## 人物状态", ""]
        characters = s.get("characters", {})
        if characters:
            for name, info in characters.items():
                info = info if isinstance(info, dict) else {}
                lines.append(f"### {name}")
                aliases = self._join(info.get("aliases", []))
                if aliases:
                    lines.append(f"- 别名：{aliases}")
                if info.get("status"):
                    lines.append(f"- 当前状态：{info['status']}")
                if info.get("goals"):
                    lines.append(f"- 当前目标：{info['goals']}")
                abilities = self._join(info.get("abilities", []))
                if abilities:
                    lines.append(f"- 能力/身份：{abilities}")
                if info.get("development"):
                    lines.append(f"- 发展轨迹：{info['development']}")
                lines.append("")
        else:
            lines.append("（暂无）")
        lines += ["---", ""]

        lines += ["## 人物关系", ""]
        relations = s.get("character_relations", [])
        if relations:
            for rel in relations:
                if not isinstance(rel, dict):
                    lines.append(f"- {rel}")
                    continue
                line = f"- **{rel.get('from', '')}** -> **{rel.get('to', '')}**：{rel.get('relation', '')}"
                if rel.get("change"):
                    line += f"（变化：{rel['change']}）"
                if rel.get("history"):
                    line += f"；{rel['history']}"
                lines.append(line)
        else:
            lines.append("（暂无）")
        lines += ["", "---", ""]

        lines += ["## 势力状态", ""]
        factions = s.get("factions", {})
        if factions:
            for name, info in factions.items():
                info = info if isinstance(info, dict) else {}
                lines.append(f"### {name}")
                aliases = self._join(info.get("aliases", []))
                if aliases:
                    lines.append(f"- 别名：{aliases}")
                if info.get("status"):
                    lines.append(f"- 状态：{info['status']}")
                members = self._join(info.get("members", []))
                if members:
                    lines.append(f"- 主要成员：{members}")
                if info.get("goals"):
                    lines.append(f"- 目标：{info['goals']}")
                rels = self._join(info.get("relations", []))
                if rels:
                    lines.append(f"- 外部关系：{rels}")
                if info.get("development"):
                    lines.append(f"- 发展：{info['development']}")
                lines.append("")
        else:
            lines.append("（暂无）")
        lines += ["---", ""]

        aliases = s.get("entity_aliases", {})
        if aliases:
            lines += ["## 实体别名表", ""]
            for alias, canonical in sorted(aliases.items()):
                if alias != canonical:
                    lines.append(f"- {alias} -> {canonical}")
            lines += ["", "---", ""]

        lines += ["## 世界观设定", ""]
        wb = s.get("worldbuilding", {})
        labels = [
            ("rules", "规则/体系"),
            ("locations", "重要地点"),
            ("items", "重要物品"),
            ("other", "其他设定"),
        ]
        any_wb = False
        for key, label in labels:
            items = wb.get(key, []) if isinstance(wb, dict) else []
            if items:
                any_wb = True
                lines.append(f"### {label}")
                for item in items:
                    lines.append(f"- {item}")
                lines.append("")
        if not any_wb:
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
