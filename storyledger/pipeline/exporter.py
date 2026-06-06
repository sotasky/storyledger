from __future__ import annotations

"""
Exporter for StoryLedger.

Converts the final Story State into:
- story_state.json  (full structured data)
- story_report.md   (human-readable report)
"""

import json
import logging
from pathlib import Path
from datetime import datetime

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
            md = self._render_markdown(story_state, source_file)
            path.write_text(md, encoding="utf-8")
            exported.append(str(path))
            logger.info(f"Markdown exported: {path}")

        return exported

    # ── JSON ──────────────────────────────────────────────────────────────────

    def _write_json(self, path: Path, data: dict):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # ── Markdown ──────────────────────────────────────────────────────────────

    def _render_markdown(self, s: dict, source_file: str) -> str:
        lines = []
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        lines += [
            "# StoryLedger — 故事分析报告",
            "",
            f"> 生成时间：{ts}  ",
            f"> 来源文件：{source_file or '未知'}",
            "",
            "---",
            "",
        ]

        # 1. 主线剧情
        lines += ["## 📖 主线剧情", "", s.get("main_plot", "（暂无）"), "", "---", ""]

        # 2. 关键事件时间线
        lines += ["## 🕒 关键事件时间线", ""]
        timeline = s.get("timeline", [])
        if timeline:
            for item in timeline:
                chars = "、".join(item.get("characters", []))
                lines.append(f"- **{item.get('event', '')}**")
                if chars:
                    lines.append(f"  - 相关人物：{chars}")
                sig = item.get("significance", "")
                if sig:
                    lines.append(f"  - 重要性：{sig}")
        else:
            lines.append("（暂无）")
        lines += ["", "---", ""]

        # 3. 人物状态
        lines += ["## 👤 人物状态", ""]
        characters = s.get("characters", {})
        if characters:
            for name, info in characters.items():
                lines.append(f"### {name}")
                lines.append(f"- **当前状态**：{info.get('status', '')}")
                lines.append(f"- **当前目标**：{info.get('goals', '')}")
                abilities = info.get("abilities", [])
                if abilities:
                    lines.append(f"- **能力特点**：{'、'.join(abilities)}")
                dev = info.get("development", "")
                if dev:
                    lines.append(f"- **发展轨迹**：{dev}")
                lines.append("")
        else:
            lines.append("（暂无）")
        lines += ["---", ""]

        # 4. 人物关系
        lines += ["## 🔗 人物关系", ""]
        relations = s.get("character_relations", [])
        if relations:
            for r in relations:
                change = f"（变化：{r['change']}）" if r.get("change") else ""
                history = f" — {r['history']}" if r.get("history") else ""
                lines.append(
                    f"- **{r.get('from','')}** → **{r.get('to','')}**：{r.get('relation','')}{change}{history}"
                )
        else:
            lines.append("（暂无）")
        lines += ["", "---", ""]

        # 5. 势力关系
        lines += ["## ⚔️ 势力关系", ""]
        factions = s.get("factions", {})
        if factions:
            for name, info in factions.items():
                lines.append(f"### {name}")
                lines.append(f"- **状态**：{info.get('status', '')}")
                members = info.get("members", [])
                if members:
                    lines.append(f"- **主要成员**：{'、'.join(members)}")
                lines.append(f"- **目标**：{info.get('goals', '')}")
                rels = info.get("relations", [])
                if rels:
                    lines.append(f"- **外部关系**：{'；'.join(rels)}")
                lines.append("")
        else:
            lines.append("（暂无）")
        lines += ["---", ""]

        # 6. 世界观设定
        lines += ["## 🌍 世界观设定", ""]
        wb = s.get("worldbuilding", {})
        sections = [
            ("世界规则", wb.get("rules", [])),
            ("重要地点", wb.get("locations", [])),
            ("重要物品", wb.get("items", [])),
            ("其他设定", wb.get("other", [])),
        ]
        any_wb = False
        for label, items in sections:
            if items:
                any_wb = True
                lines.append(f"**{label}**")
                for item in items:
                    lines.append(f"- {item}")
                lines.append("")
        if not any_wb:
            lines.append("（暂无）")
        lines += ["---", ""]

        # 7. 伏笔与回收
        lines += ["## 🎣 伏笔与回收", ""]
        fs = s.get("foreshadowing", {})
        open_fs = fs.get("open", [])
        resolved_fs = fs.get("resolved", [])
        if open_fs:
            lines.append("**未回收伏笔**")
            for item in open_fs:
                lines.append(f"- {item}")
            lines.append("")
        if resolved_fs:
            lines.append("**已回收伏笔**")
            for item in resolved_fs:
                lines.append(f"- {item}")
            lines.append("")
        if not open_fs and not resolved_fs:
            lines.append("（暂无）")
        lines += ["---", ""]

        # 8. 水文压缩记录
        lines += ["## 💧 低价值水文压缩记录", ""]
        filler = s.get("filler_log", [])
        if filler:
            for i, entry in enumerate(filler, 1):
                lines.append(f"{i}. {entry}")
        else:
            lines.append("（暂无）")
        lines.append("")

        return "\n".join(lines)
