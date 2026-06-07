#!/usr/bin/env python3
"""Quick LLM connectivity test. Edit TEST_MODEL to target a specific model."""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))


from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env if present

from storyledger.config import Config
from storyledger.llm.router import build_client_for_model

# ── Configure ──────────────────────────────────────────────────────────────────
TEST_MODEL = "dashscope/qwen3.7-plus"   # ← change this
TEST_PROMPT = "用一句话介绍你自己。"
# ──────────────────────────────────────────────────────────────────────────────

cfg = Config("config.yaml")
all_models = {m.id: m for m in cfg.llm.models}

if TEST_MODEL not in all_models:
    print(f"❌ Model '{TEST_MODEL}' not found or not enabled.")
    print(f"   Available: {list(all_models.keys())}")
    sys.exit(1)

model = all_models[TEST_MODEL]
print(f"model    : {model.id}")
print(f"provider : {model.provider}")
print(f"endpoint : {model.base_url or '(SDK default)'}")
print(f"key_env  : {model.api_key_env} = {'SET' if model.api_key else '❌ NOT SET'}")
print(f"json_mode: {model.json_mode}")
print(f"temp     : {model.temperature}")
print(f"prompt   : {TEST_PROMPT}")
print("-" * 50)

try:
    client = build_client_for_model(model)
    resp = client.complete(TEST_PROMPT)
    print(f"✅ response: {resp.content}")
except Exception as e:
    print(f"❌ error: {e}")
    sys.exit(1)
