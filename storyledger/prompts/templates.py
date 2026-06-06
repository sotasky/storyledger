from __future__ import annotations

"""
Runtime prompts for StoryLedger.

All prompts used to call LLMs are defined here for easy inspection and tuning.
Each function returns a (system, user_prompt) tuple.
"""

from typing import Optional


# ── Shared system prompt ──────────────────────────────────────────────────────

SYSTEM_BASE = """你是一个专业的文学分析助手，专门处理中文网络小说。
你的任务是从小说文本中精准提取结构化信息，不添加主观评价，不捏造内容。
所有输出必须是合法的 JSON 格式，除 JSON 之外不输出任何其他内容。"""


# ── Chunk Summary ─────────────────────────────────────────────────────────────

def chunk_summary_prompt(chunk_text: str, chunk_index: int, chapter_hint: str = "") -> tuple[str, str]:
    """
    Prompt for summarizing a single chunk of text.
    Returns (system, user_prompt).
    """
    chapter_note = f"（当前章节：{chapter_hint}）" if chapter_hint else ""
    user_prompt = f"""请分析以下小说片段{chapter_note}，提取结构化信息。

<text>
{chunk_text}
</text>

请输出以下 JSON 结构，所有字段都必须存在，没有信息则填空列表或空字符串：

{{
  "chunk_index": {chunk_index},
  "plot_points": ["主线剧情事件列表，每条一句话"],
  "events": [
    {{"event": "事件描述", "characters": ["相关人物"], "significance": "重要性说明"}}
  ],
  "characters": [
    {{"name": "人物名", "status": "当前状态/处境", "actions": ["本段行动"], "goals": "当前目标"}}
  ],
  "character_relations": [
    {{"from": "人物A", "to": "人物B", "relation": "关系描述", "change": "关系变化（如有）"}}
  ],
  "factions": [
    {{"name": "势力名", "status": "当前状态", "actions": ["本段行动"]}}
  ],
  "worldbuilding": ["新出现的世界观设定、规则、地点、物品等"],
  "foreshadowing": [
    {{"type": "埋伏/回收", "content": "伏笔内容描述"}}
  ],
  "filler_content": "水文/低价值内容摘要（如无则填空字符串）",
  "chapter_hint": "{chapter_hint}"
}}"""
    return SYSTEM_BASE, user_prompt


# ── Batch Summary ─────────────────────────────────────────────────────────────

def batch_summary_prompt(chunk_summaries: list[dict], batch_index: int) -> tuple[str, str]:
    """
    Prompt for merging multiple chunk summaries into a batch summary.
    Returns (system, user_prompt).
    """
    import json
    summaries_text = json.dumps(chunk_summaries, ensure_ascii=False, indent=2)

    user_prompt = f"""以下是小说连续片段的分析结果（批次 {batch_index}），请合并为一个更高层次的批次摘要。

<chunk_summaries>
{summaries_text}
</chunk_summaries>

请整合以上信息，输出以下 JSON 结构：

{{
  "batch_index": {batch_index},
  "plot_summary": "本批次主线剧情的连贯叙述（3-8句话）",
  "key_events": [
    {{"event": "事件描述", "characters": ["相关人物"], "significance": "重要性"}}
  ],
  "character_updates": [
    {{"name": "人物名", "status": "最新状态", "development": "本批次角色发展"}}
  ],
  "relation_changes": [
    {{"from": "人物A", "to": "人物B", "relation": "关系", "change": "变化"}}
  ],
  "faction_updates": [
    {{"name": "势力名", "status": "最新状态", "development": "本批次发展"}}
  ],
  "new_worldbuilding": ["本批次新增世界观设定"],
  "foreshadowing_updates": [
    {{"type": "埋伏/回收", "content": "内容"}}
  ],
  "filler_summary": "本批次水文内容概述（如无则填空字符串）"
}}"""
    return SYSTEM_BASE, user_prompt


# ── Story State Update ────────────────────────────────────────────────────────

def story_state_update_prompt(
    current_state: dict,
    batch_summary: dict,
) -> tuple[str, str]:
    """
    Prompt for merging a batch summary into the global Story State.
    Returns (system, user_prompt).
    """
    import json
    state_text = json.dumps(current_state, ensure_ascii=False, indent=2)
    batch_text = json.dumps(batch_summary, ensure_ascii=False, indent=2)

    user_prompt = f"""请将新的批次摘要合并到全局故事状态（Story State）中。

<current_story_state>
{state_text}
</current_story_state>

<new_batch_summary>
{batch_text}
</new_batch_summary>

请更新并输出完整的全局故事状态 JSON，必须包含以下所有字段：

{{
  "main_plot": "迄今为止主线剧情的完整叙述（持续累积更新）",
  "timeline": [
    {{"event": "事件", "characters": ["人物"], "significance": "重要性"}}
  ],
  "characters": {{
    "人物名": {{
      "status": "当前状态",
      "goals": "当前目标",
      "abilities": ["能力特点"],
      "development": "角色发展轨迹摘要"
    }}
  }},
  "character_relations": [
    {{"from": "人物A", "to": "人物B", "relation": "关系", "history": "关系发展历史"}}
  ],
  "factions": {{
    "势力名": {{
      "status": "当前状态",
      "members": ["主要成员"],
      "goals": "势力目标",
      "relations": ["与其他势力关系"]
    }}
  }},
  "worldbuilding": {{
    "rules": ["世界规则/体系"],
    "locations": ["重要地点"],
    "items": ["重要道具/物品"],
    "other": ["其他设定"]
  }},
  "foreshadowing": {{
    "open": ["未回收的伏笔列表"],
    "resolved": ["已回收的伏笔列表"]
  }},
  "filler_log": ["水文内容压缩记录，每条对应一个批次"]
}}"""
    return SYSTEM_BASE, user_prompt
