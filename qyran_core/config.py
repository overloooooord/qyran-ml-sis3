"""Configuration for QYRAN SIS-3 ML Pipeline (100% On-Premise / Self-Contained)."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SCENARIOS_DIR = DATA_DIR / "scenarios"

WHISPER_MODEL_ID = os.getenv("QYRAN_WHISPER_MODEL", "openai/whisper-large-v3-turbo")
NLI_MODEL_ID = os.getenv("QYRAN_NLI_MODEL", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
WHISPER_LOCAL_ONLY = os.getenv("QYRAN_LOCAL_ONLY", "1") == "1"

LOCAL_LLM_URL = os.getenv("QYRAN_LLM_URL", "http://127.0.0.1:1234/v1")
LOCAL_LLM_MODEL = os.getenv("QYRAN_LLM_MODEL", "")
LOCAL_LLM_ENABLED = os.getenv("QYRAN_LLM_ENABLED", "0") == "1"

KZ_AI_LAW_PROFILE = {
    "system_name": "QYRAN Operational Dispatch Triage & Voice-to-Intelligence",
    "version": "2.0.0-sis3",
    "law_reference": "Law of the Republic of Kazakhstan No. 230-VIII 'On Artificial Intelligence' (effective 18.01.2026)",
    "risk_tier": "HIGH",
    "hitl_policy": "MANDATORY_HUMAN_APPROVAL",
    "confidence_recheck_threshold": 0.78,
}
