# StoryLedger

> **🤖 Vibe Coding 项目声明**  
> 本项目完全通过 AI 编程（Vibe Coding）生成，非人工手写代码。  
> 代码由自然语言描述需求、AI 模型自主编写， humans only review & debug.  
> —— *This is a pure Vibe Coding project, AI-generated, not hand-crafted.*

**长篇小说增量故事线构建器**

自动读取超长篇网络小说，通过分块摘要 → 批次合并 → Story State 更新的 pipeline，逐步提炼结构化剧情数据库，输出 Markdown + JSON 报告。

---

## 功能特性

- **自动章节识别**：正则识别"第X章"等常见章节标题，无章节时自动降级为 token 切块
- **增量处理**：`分块摘要 → 批次摘要 → 全局 Story State 更新`，解决大模型 context 限制
- **5 类剧情摘要提取**：主线剧情、关键事件时间线、人物状态、伏笔与回收、水文压缩记录
- **断点续处理**：所有中间结果持久化，程序中断后自动从上次位置继续
- **多模型支持**：Claude、OpenAI、Gemini、Ollama、本地 OpenAI-compatible API
- **限流保护**：Token Bucket 限流，默认 20 RPM，配置文件可调
- **模型回退**：可配置回退链，主模型失败后自动切换备用模型
- **输出格式**：Markdown 报告 + JSON 数据文件

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

根据你使用的模型供应商，选择性安装：

```bash
pip install anthropic          # Claude
pip install openai             # OpenAI / Ollama / 本地 API
pip install google-generativeai # Gemini
```

### 2. 配置 API Key

```bash
# Claude
export ANTHROPIC_API_KEY=sk-ant-...

# OpenAI
export OPENAI_API_KEY=sk-...

# Gemini
export GEMINI_API_KEY=...
```

### 3. 编辑配置

复制并修改 `config.yaml`：

```yaml
input:
  file: "your_novel.txt"

llm:
  provider: "claude"        # 选择你的供应商

chunking:
  chunk_tokens: 2000        # 每个 chunk 的 token 上限
  batch_size: 5             # 每批次合并的 chunk 数量
```

### 4. 运行

```bash
# 基础运行（使用 config.yaml）
python main.py

# 指定输入文件
python main.py --input novel.txt

# 指定配置文件
python main.py --config my_config.yaml

# 清除进度，从头开始
python main.py --reset
```

---

## 配置说明

```yaml
# 限流配置
llm:
  rate_limit:
    enabled: true
    rpm: 20              # 每分钟最多 20 个请求

  # 重试配置
  retry:
    max_attempts: 3      # 失败后最多重试 3 次
    backoff_seconds: 5   # 首次退避 5s，每次翻倍

  # 模型回退（可选）
  fallback:
    enabled: false       # 设为 true 开启回退
    chain:
      - provider: "claude"
        model: "claude-sonnet-4-20250514"
      - provider: "openai"
        model: "gpt-4o-mini"
```

### 使用 Ollama（本地模型）

```yaml
llm:
  provider: "ollama"
  providers:
    ollama:
      model: "llama3"
      base_url: "http://localhost:11434/v1"
```

### 使用本地 OpenAI-compatible API

```yaml
llm:
  provider: "openai_compatible"
  providers:
    openai_compatible:
      model: "your-model"
      base_url: "http://localhost:8000/v1"
      api_key_env: "LOCAL_API_KEY"
```

---

## 项目结构

```
storyledger/
├── config.yaml                      # 用户配置
├── main.py                          # 入口
├── requirements.txt
├── README.md
├── storyledger/
│   ├── config.py                    # 配置加载
│   ├── readers/
│   │   ├── base.py                  # BaseReader 抽象接口（可扩展 epub/mobi）
│   │   └── txt.py                   # TxtReader 实现
│   ├── llm/
│   │   ├── base.py                  # BaseLLMClient 抽象接口
│   │   ├── claude_client.py         # Claude
│   │   ├── openai_client.py         # OpenAI / Ollama / 本地 API
│   │   ├── gemini_client.py         # Gemini
│   │   └── router.py                # 限流 + 重试 + 回退
│   ├── pipeline/
│   │   ├── chunker.py               # 章节识别 + token 切块
│   │   ├── summarizer.py            # Chunk/Batch 摘要 + State 更新
│   │   ├── state_manager.py         # 持久化 + 断点续处理
│   │   └── exporter.py              # Markdown + JSON 导出
│   └── prompts/
│       └── templates.py             # 所有 Runtime Prompts
├── output/                          # 输出报告目录
└── .progress/                       # 断点状态目录（自动生成）
    ├── checkpoint.json
    ├── story_state.json
    ├── chunks/chunk_00000.json ...
    └── batches/batch_0000.json ...
```

---

## 输出说明

运行完成后，`output/` 目录下生成：

- `story_state_YYYYMMDD_HHMMSS.json`：完整结构化 Story State
- `story_report_YYYYMMDD_HHMMSS.md`：可读的 Markdown 分析报告

报告包含：
- 📖 主线剧情
- 🕒 关键事件时间线
- 👤 人物状态
- 🎣 伏笔与回收
- 💧 低价值水文压缩记录

---

## 扩展指南

### 添加新的文件格式（如 epub）

1. 在 `storyledger/readers/` 新建 `epub.py`
2. 继承 `BaseReader`，实现 `read()` 和 `supports()`
3. 在 `storyledger/readers/txt.py` 的 `get_reader()` 中注册

```python
# storyledger/readers/epub.py
from storyledger.readers.base import BaseReader, RawText

class EpubReader(BaseReader):
    @classmethod
    def supports(cls, path: str) -> bool:
        return path.lower().endswith(".epub")

    def read(self, path: str, encoding: str = "utf-8") -> RawText:
        # 实现 epub 解析逻辑
        ...
```

### 添加新的 LLM 供应商

1. 在 `storyledger/llm/` 新建客户端文件
2. 继承 `BaseLLMClient`，实现 `complete()` 和 `provider_name`
3. 在 `storyledger/llm/router.py` 的 `build_client()` 中注册

---

## 注意事项

- 本项目对每个 chunk/batch 结果持久化到 `.progress/`，中途中断后重新运行会自动续处理
- 如果需要重新处理整本小说，使用 `--reset` 参数清除进度
- 调整 `chunk_tokens` 和 `batch_size` 可以平衡处理粒度和 API 调用次数
- 中文小说建议 `chunk_tokens: 1500~3000`，根据目标模型的 context 窗口调整
