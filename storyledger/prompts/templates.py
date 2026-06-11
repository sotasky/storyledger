from __future__ import annotations

"""
Runtime prompts for StoryLedger.

Each function returns a (system, user_prompt) tuple.
"""

import json

from storyledger.schema import SCHEMA_VERSION

SYSTEM_BASE = """你是中文长篇网文的剧情摘要助手。
目标是降维压缩，而不是结构化扩写。
只保留会影响后续剧情理解的信息；可以丢弃重复描写、寒暄、赶路、氛围铺陈、无新信息对话和水文。
不要编造原文没有的信息。
输出语言硬性要求：JSON key 使用指定英文 key；所有字符串值必须使用简体中文。人物、势力、地点、物品名称必须保留原文中文名，不要翻译成英文或拼音。
除合法 JSON 外不要输出任何内容。"""

LANGUAGE_RULES = """语言要求：
- JSON key 保持模板中的英文 key。
- JSON 字符串值必须全部使用简体中文。
- 人物名、势力名、地点名、物品名保留原文中文写法。
- 禁止把“徐凤年”写成 “Xu Fengnian”，禁止使用英文剧情概述。
- 如果原文中有英文专有名词，可以保留；除此之外不要输出英文句子。"""


def chunk_summary_prompt(
    chunk_text: str,
    chunk_index: int,
    chapter_hint: str = "",
    previous_context: str = "",
) -> tuple[str, str]:
    """Compatibility prompt for one raw chunk. The main pipeline summarizes batches."""
    context_block = ""
    if previous_context:
        context_block = f"""
<previous_context>
{previous_context}
</previous_context>
"""

    user_prompt = f"""请压缩下面这个小说片段，只输出 v{SCHEMA_VERSION} JSON。
{LANGUAGE_RULES}

{context_block}
<source>
chunk_index: {chunk_index}
chapter_hint: {chapter_hint}
</source>

<text>
{chunk_text}
</text>

摘要原则：
- summary 是主产物，写本片段真正推进剧情的内容。
- summary 必须有叙事可读性，像在讲剧情，而不是在说明“本片段/本批次讲了什么”。
- 不要使用“本片段围绕……展开”“本批次主要讲述……”“剧情聚焦于……”这类元话术开头。
- key_events 只收录会影响后续理解的事件；不要逐段复述。
- character_state_changes 只记录目标、立场、关系、处境、能力暴露或重要决定的变化；不要记录只是出场的人。
- open_threads 只记录值得后续追踪的伏笔或悬念。
- discarded_filler 用一句话概括被压缩或丢弃的水文。

输出 JSON：
{{
  "schema_version": {SCHEMA_VERSION},
  "chunk_index": {chunk_index},
  "chapter_hint": {json.dumps(chapter_hint, ensure_ascii=False)},
  "summary": "用自然叙事写出的剧情压缩摘要",
  "key_events": [
    {{
      "summary": "推动剧情的事件",
      "characters": ["核心人物"],
      "source_chunks": [{chunk_index}]
    }}
  ],
  "character_state_changes": [
    {{
      "name": "人物名",
      "change": "本片段发生的新变化"
    }}
  ],
  "open_threads": ["新出现且值得追踪的伏笔或悬念"],
  "resolved_threads": ["本片段回收的伏笔或悬念"],
  "discarded_filler": "被压缩或丢弃的水文概括"
}}"""
    return SYSTEM_BASE, user_prompt


def batch_summary_prompt(
    raw_chunks: list[dict],
    batch_index: int,
    overlap_context: dict | None = None,
) -> tuple[str, str]:
    """Prompt for summarizing multiple raw chunks into one compact batch summary."""
    chunk_indices = [
        item.get("chunk_index")
        for item in raw_chunks
        if isinstance(item, dict) and item.get("chunk_index") is not None
    ]
    first_chunk = min(chunk_indices) if chunk_indices else None
    last_chunk = max(chunk_indices) if chunk_indices else None
    chapters = []
    for item in raw_chunks:
        chapter = str(item.get("chapter_hint") or "").strip()
        if chapter and chapter not in chapters:
            chapters.append(chapter)

    chunks_text = json.dumps(raw_chunks, ensure_ascii=False, indent=2)
    context_block = ""
    if overlap_context and overlap_context.get("text"):
        context_block = f"""
<batch_overlap_context>
{json.dumps(overlap_context, ensure_ascii=False, indent=2)}
</batch_overlap_context>

batch_overlap_context 只用于承接上一个 batch 末尾的句子、对话、人物动作和场景。
不要把 batch_overlap_context 当成本批新剧情总结；只有当前 raw_chunks 中继续发生或改变的信息，才写入 summary/key_events/character_state_changes。
"""

    user_prompt = f"""下面是连续的小说原文 chunks。请把它们作为一个整体做剧情摘要，输出 v{SCHEMA_VERSION} batch summary。
{LANGUAGE_RULES}

{context_block}
<raw_chunks>
{chunks_text}
</raw_chunks>

摘要原则：
- 这是降维压缩，不是信息抽取清单。
- summary 是主产物，必须有叙事可读性，像在讲剧情，而不是在说明“本批次/本段落的内容”。
- summary 直接从人物行动、冲突、转折写起；不要使用“本批次围绕……展开”“本段主要讲述……”“剧情聚焦于……”这类元话术。
- batch_overlap_context 是前一批末尾上下文，不属于当前 chunk_range；不要单独总结其中已经结束的旧剧情。
- 只保留会影响后续剧情理解的信息；宁可遗漏低价值内容，也不要把原文扩写。
- 重复描写、寒暄、赶路、战斗过程、气氛铺陈、无新信息对话，应合并、压缩或丢弃。
- key_events 只写真正推动剧情的事件，不要按段落流水账。
- character_state_changes 只记录人物发生明确变化的情况：目标变化、立场变化、关系变化、身份/处境变化、能力暴露或受损、做出影响后续的重要决定。
- 不要把只是出场、说话、旁观、重复已知性格的人写进 character_state_changes。
- open_threads/resolved_threads 只记录值得后续追踪的伏笔、悬念或回收。

输出 JSON：
{{
  "schema_version": {SCHEMA_VERSION},
  "batch_index": {batch_index},
  "chunk_range": {{"start": {json.dumps(first_chunk)}, "end": {json.dumps(last_chunk)}}},
  "chapters": {json.dumps(chapters, ensure_ascii=False)},
  "summary": "用自然叙事写出的剧情压缩摘要",
  "key_events": [
    {{
      "summary": "真正推动剧情的事件",
      "characters": ["核心人物"],
      "source_chunks": [0]
    }}
  ],
  "character_state_changes": [
    {{
      "name": "人物名",
      "change": "只写本批发生的新变化"
    }}
  ],
  "open_threads": ["新出现且值得后续追踪的伏笔或悬念"],
  "resolved_threads": ["本批回收的伏笔或悬念"],
  "discarded_filler": "被压缩或丢弃的水文内容概括"
}}"""
    return SYSTEM_BASE, user_prompt


def story_state_delta_prompt(state_context: dict, batch_summary_group: dict) -> tuple[str, str]:
    """Prompt for producing a compact state delta from a group of batch summaries."""
    context_text = json.dumps(state_context, ensure_ascii=False, indent=2)
    batch_text = json.dumps(batch_summary_group, ensure_ascii=False, indent=2)
    state_update_index = (
        batch_summary_group.get("state_update_index", 0)
        if isinstance(batch_summary_group, dict)
        else 0
    )
    batch_range = (
        batch_summary_group.get("batch_range", {})
        if isinstance(batch_summary_group, dict)
        else {}
    )

    user_prompt = f"""请根据 v{SCHEMA_VERSION} batch summary group 生成 v{SCHEMA_VERSION} Story State delta。
{LANGUAGE_RULES}

不要输出完整 Story State，只输出需要追加或更新的增量。
目标是维护一份轻量的全书剧情记忆，不要扩写成百科或知识图谱。

<state_context>
{context_text}
</state_context>

<batch_summary_group>
{batch_text}
</batch_summary_group>

更新原则：
- main_plot_append 写这一组 batch summaries 应进入全局主线的压缩剧情。
- main_plot_append 必须有叙事可读性，直接写人物行动、冲突和结果；不要写“这一组 batch summaries 围绕……”或“本次状态更新记录……”。
- timeline_append 只追加关键剧情事件，不要记录水文。
- upsert_characters 只更新发生明确状态变化的人物，不要新增只是出场的人。
- foreshadowing_open_append/foreshadowing_resolve 只处理值得后续追踪的悬念。
- filler_log_append 只用一句话记录被丢弃的水文类型或内容。

输出 JSON：
{{
  "schema_version": {SCHEMA_VERSION},
  "state_update_index": {json.dumps(state_update_index)},
  "batch_range": {json.dumps(batch_range, ensure_ascii=False)},
  "main_plot_append": "用自然叙事写出的全局主线追加内容",
  "timeline_append": [
    {{
      "event": "关键剧情事件",
      "characters": ["核心人物"],
      "source_chunks": [0]
    }}
  ],
  "upsert_characters": {{
    "人物名": {{
      "status": "最新状态或处境",
      "development": "本批造成的人物变化"
    }}
  }},
  "foreshadowing_open_append": ["新增且值得追踪的伏笔或悬念"],
  "foreshadowing_resolve": [
    {{"match": "要回收的伏笔关键词", "resolution": "回收说明"}}
  ],
  "filler_log_append": ["被压缩或丢弃的水文概括"]
}}"""
    return SYSTEM_BASE, user_prompt
