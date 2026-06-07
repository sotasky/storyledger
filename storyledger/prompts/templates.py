from __future__ import annotations

"""
Runtime prompts for StoryLedger.

Each function returns a (system, user_prompt) tuple.
"""

import json


SCHEMA_VERSION = 2

SYSTEM_BASE = """你是一个专业的中文长篇小说结构化分析助手。
任务：从原文或摘要中提取可追溯、可合并的结构化信息。
约束：
1. 不添加原文没有的信息，不做主观评价。
2. 人名、势力、地点、物品要归一到稳定的 canonical_name。
3. 事件必须保留顺序、来源和重要性，方便后续程序合并。
4. 所有输出必须是合法 JSON，除 JSON 外不要输出任何内容。"""


def chunk_summary_prompt(
    chunk_text: str,
    chunk_index: int,
    chapter_hint: str = "",
    previous_context: str = "",
) -> tuple[str, str]:
    """Prompt for summarizing one raw text chunk."""
    chapter_note = f"当前章节：{chapter_hint}" if chapter_hint else "当前章节：未知"
    context_block = ""
    if previous_context:
        context_block = f"""
<previous_context>
{previous_context}
</previous_context>

previous_context 只用于承接代词、别名和跨段事件；不要把未在当前文本继续出现的内容当作当前片段新事件。
"""

    user_prompt = f"""请分析下面的小说片段，输出 v{SCHEMA_VERSION} chunk summary。

{context_block}
<source>
chunk_index: {chunk_index}
{chapter_note}
</source>

<text>
{chunk_text}
</text>

输出 JSON。所有字段必须存在；没有信息时用空数组、空对象或空字符串。

{{
  "schema_version": {SCHEMA_VERSION},
  "chunk_index": {chunk_index},
  "chapter_hint": "{chapter_hint}",
  "source": {{
    "chunk_index": {chunk_index},
    "chapter_hint": "{chapter_hint}"
  }},
  "plot_points": [
    "当前片段主线剧情点，每条一句话，按出现顺序"
  ],
  "events": [
    {{
      "sequence_in_chunk": 1,
      "event": "事件描述，使用明确主语，避免只写他/她",
      "event_type": "plot|battle|dialogue|travel|reveal|relationship|worldbuilding|foreshadowing|filler",
      "importance": 1,
      "characters": ["人物 canonical_name"],
      "significance": "为什么这件事重要",
      "evidence_quote": "不超过40字的原文短证据",
      "source": {{
        "chunk_index": {chunk_index},
        "chapter_hint": "{chapter_hint}",
        "sequence_in_chunk": 1
      }}
    }}
  ],
  "entities": [
    {{
      "canonical_name": "标准名",
      "aliases": ["别名、称号、代称"],
      "entity_type": "character|faction|location|item|concept",
      "status": "当前状态或简述",
      "evidence_quote": "不超过40字的原文短证据",
      "source": {{"chunk_index": {chunk_index}, "chapter_hint": "{chapter_hint}"}}
    }}
  ],
  "characters": [
    {{
      "name": "文本中出现的名字",
      "canonical_name": "稳定标准名",
      "aliases": ["别名、称号"],
      "status": "当前状态/处境",
      "actions": ["本段行动，按顺序"],
      "goals": "当前目标",
      "abilities": ["能力、武学、身份特征"],
      "evidence_quote": "不超过40字的原文短证据"
    }}
  ],
  "character_relations": [
    {{
      "from": "人物A canonical_name",
      "to": "人物B canonical_name",
      "relation": "关系描述",
      "change": "本段关系变化，如无则空字符串",
      "evidence_quote": "不超过40字的原文短证据",
      "source": {{"chunk_index": {chunk_index}, "chapter_hint": "{chapter_hint}"}}
    }}
  ],
  "factions": [
    {{
      "canonical_name": "势力标准名",
      "aliases": ["别名"],
      "status": "当前状态",
      "members": ["相关成员 canonical_name"],
      "actions": ["本段行动"],
      "evidence_quote": "不超过40字的原文短证据"
    }}
  ],
  "worldbuilding": [
    {{
      "category": "rule|location|item|custom|history|other",
      "name": "设定名",
      "description": "设定内容",
      "evidence_quote": "不超过40字的原文短证据",
      "source": {{"chunk_index": {chunk_index}, "chapter_hint": "{chapter_hint}"}}
    }}
  ],
  "foreshadowing": [
    {{
      "status": "open|resolved",
      "type": "埋伏|回收",
      "content": "伏笔或回收内容",
      "related_entities": ["相关实体 canonical_name"],
      "evidence_quote": "不超过40字的原文短证据",
      "source": {{"chunk_index": {chunk_index}, "chapter_hint": "{chapter_hint}"}}
    }}
  ],
  "filler_content": "低信息密度内容的压缩摘要，如无则空字符串"
}}"""
    return SYSTEM_BASE, user_prompt


def batch_summary_prompt(chunk_summaries: list[dict], batch_index: int) -> tuple[str, str]:
    """Prompt for merging chunk summaries into one v2 batch summary."""
    summaries_text = json.dumps(chunk_summaries, ensure_ascii=False, indent=2)
    chunk_indices = [
        s.get("chunk_index")
        for s in chunk_summaries
        if isinstance(s, dict) and s.get("chunk_index") is not None
    ]
    first_chunk = min(chunk_indices) if chunk_indices else None
    last_chunk = max(chunk_indices) if chunk_indices else None

    user_prompt = f"""下面是连续小说片段的 v{SCHEMA_VERSION} chunk summaries。请合并为一个 v{SCHEMA_VERSION} batch summary。

<chunk_summaries>
{summaries_text}
</chunk_summaries>

合并要求：
1. 同一实体使用 canonical_name 合并，保留 aliases。
2. key_events 必须保留 chunk_index、sequence_in_chunk、event_type、importance 和 evidence_quote。
3. plot_core 只保留本批次真正推动剧情的内容。
4. discarded_filler 记录低信息密度内容，不要混进 plot_core。

输出 JSON：

{{
  "schema_version": {SCHEMA_VERSION},
  "batch_index": {batch_index},
  "chunk_range": {{"start": {json.dumps(first_chunk)}, "end": {json.dumps(last_chunk)}}},
  "plot_core": [
    {{
      "order": 1,
      "summary": "一条核心剧情推进",
      "source_chunks": [0],
      "importance": 1
    }}
  ],
  "key_events": [
    {{
      "event": "事件描述",
      "characters": ["人物 canonical_name"],
      "significance": "重要性",
      "event_type": "plot|battle|dialogue|travel|reveal|relationship|worldbuilding|foreshadowing|filler",
      "importance": 1,
      "chunk_index": 0,
      "sequence_in_chunk": 1,
      "evidence_quote": "不超过40字的证据"
    }}
  ],
  "state_changes": {{
    "characters": [
      {{
        "canonical_name": "人物标准名",
        "aliases": ["别名"],
        "status": "本批次结束时状态",
        "goals": "本批次结束时目标",
        "abilities": ["能力/身份"],
        "development": "本批次人物发展",
        "evidence_quote": "不超过40字的证据"
      }}
    ],
    "relations": [
      {{
        "from": "人物A canonical_name",
        "to": "人物B canonical_name",
        "relation": "关系",
        "change": "变化",
        "evidence_quote": "不超过40字的证据"
      }}
    ],
    "factions": [
      {{
        "canonical_name": "势力标准名",
        "aliases": ["别名"],
        "status": "本批次结束时状态",
        "members": ["成员 canonical_name"],
        "development": "本批次势力发展",
        "evidence_quote": "不超过40字的证据"
      }}
    ],
    "worldbuilding": [
      {{
        "category": "rule|location|item|custom|history|other",
        "name": "设定名",
        "description": "设定内容",
        "evidence_quote": "不超过40字的证据"
      }}
    ]
  }},
  "open_threads": [
    {{
      "content": "尚未回收的伏笔/悬念",
      "related_entities": ["实体 canonical_name"],
      "source_chunks": [0],
      "evidence_quote": "不超过40字的证据"
    }}
  ],
  "resolved_threads": [
    {{
      "content": "已回收伏笔/已解决悬念",
      "related_entities": ["实体 canonical_name"],
      "source_chunks": [0],
      "evidence_quote": "不超过40字的证据"
    }}
  ],
  "discarded_filler": [
    {{
      "summary": "低价值内容压缩记录",
      "source_chunks": [0]
    }}
  ],
  "entity_registry_delta": [
    {{
      "canonical_name": "实体标准名",
      "aliases": ["别名、称号"],
      "entity_type": "character|faction|location|item|concept",
      "evidence_quote": "不超过40字的证据"
    }}
  ]
}}"""
    return SYSTEM_BASE, user_prompt


def story_state_delta_prompt(state_context: dict, batch_summary: dict) -> tuple[str, str]:
    """Prompt for producing a state delta from bounded Story State context."""
    context_text = json.dumps(state_context, ensure_ascii=False, indent=2)
    batch_text = json.dumps(batch_summary, ensure_ascii=False, indent=2)
    batch_index = batch_summary.get("batch_index", 0) if isinstance(batch_summary, dict) else 0

    user_prompt = f"""请根据 v{SCHEMA_VERSION} batch summary 生成 v{SCHEMA_VERSION} Story State delta。

重要：不要输出完整 Story State。只输出需要 append/upsert/resolve 的增量操作。
state_context 是从完整 Story State 裁剪出来的有界上下文，仅用于去重、判断伏笔是否已存在、选择 canonical_name。

<state_context>
{context_text}
</state_context>

<batch_summary>
{batch_text}
</batch_summary>

输出 JSON：

{{
  "schema_version": {SCHEMA_VERSION},
  "batch_index": {batch_index},
  "main_plot_append": "本批次应追加到主线剧情中的简明叙述",
  "timeline_append": [
    {{
      "event": "事件",
      "characters": ["人物 canonical_name"],
      "significance": "重要性",
      "event_type": "plot|battle|dialogue|travel|reveal|relationship|worldbuilding|foreshadowing|filler",
      "importance": 1,
      "source": {{"batch_index": {batch_index}, "chunk_index": 0, "sequence_in_chunk": 1}},
      "evidence_quote": "不超过40字的证据"
    }}
  ],
  "upsert_characters": {{
    "人物 canonical_name": {{
      "aliases": ["别名、称号"],
      "status": "最新状态",
      "goals": "最新目标",
      "abilities": ["能力/身份"],
      "development": "追加的人物发展摘要"
    }}
  }},
  "upsert_character_relations": [
    {{
      "from": "人物A canonical_name",
      "to": "人物B canonical_name",
      "relation": "当前关系",
      "change": "本批次变化",
      "history_append": "关系发展追加摘要"
    }}
  ],
  "upsert_factions": {{
    "势力 canonical_name": {{
      "aliases": ["别名"],
      "status": "最新状态",
      "members": ["成员 canonical_name"],
      "goals": "目标",
      "relations": ["与其他势力关系"],
      "development": "追加的发展摘要"
    }}
  }},
  "worldbuilding_append": {{
    "rules": ["规则/体系"],
    "locations": ["地点"],
    "items": ["物品"],
    "other": ["其他设定"]
  }},
  "foreshadowing_open_append": ["新增未回收伏笔"],
  "foreshadowing_resolve": [
    {{"match": "要回收的未回收伏笔关键词", "resolution": "回收说明"}}
  ],
  "filler_log_append": ["低价值内容压缩记录"],
  "entity_aliases_upsert": {{
    "别名": "canonical_name"
  }}
}}"""
    return SYSTEM_BASE, user_prompt
