"""FastAPI Inference Service for QYRAN Dispatch Classifier & Audio/Vision Triage (SIS-3)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from qyran_core.audio_dsp import analyze_audio, apply_radio_degradation, decode_to_16k_mono, load_wav_16k
from qyran_core.neural_bridge import NeuralBridge
from qyran_core.nlp_engine import extract_operational_intelligence
from qyran_core.scenarios import SCENARIOS_DIR, build_scenarios
from qyran_core.vision_engine import analyze_frame_bytes

ROOT = Path(__file__).resolve().parent
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
MODEL_URI = os.getenv("MLFLOW_MODEL_URI", "models:/qyran-dispatch-classifier@champion")

app = FastAPI(
    title="QYRAN Operational Dispatch Triage API (SIS-3)",
    description=(
        "MLflow-registered Emergency Dispatch Classifier trained on real Disaster Response data, "
        "integrated with QYRAN Audio DSP, Kazakh/Russian RadioRepair-v2, and Edge Vision."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SCENARIOS = build_scenarios()
neural_bridge = NeuralBridge()
_MODEL = None
_MODEL_SOURCE = None


def get_model():
    """Load champion pipeline from MLflow Model Registry (fallback to local model.joblib)."""
    global _MODEL, _MODEL_SOURCE
    if _MODEL is not None:
        return _MODEL, _MODEL_SOURCE

    try:
        mlflow.set_tracking_uri(TRACKING_URI)
        _MODEL = mlflow.sklearn.load_model(MODEL_URI)
        _MODEL_SOURCE = f"mlflow ({MODEL_URI})"
    except Exception as exc:
        local_path = ROOT / "model.joblib"
        if not local_path.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Model unavailable in MLflow ({exc}) and {local_path} missing. Run train.py first.",
            )
        _MODEL = joblib.load(local_path)
        _MODEL_SOURCE = "local (model.joblib)"
    return _MODEL, _MODEL_SOURCE


def explain_text_contributions(model: Any, text: str, top_k: int = 8) -> list[dict[str, float | str]]:
    """Compute genuine per-token log-odds contributions from the trained TF-IDF + linear model."""
    try:
        steps = getattr(model, "named_steps", None)
        if not steps or "tfidf" not in steps or "clf" not in steps:
            return []
        vec = steps["tfidf"]
        clf = steps["clf"]
        if not hasattr(clf, "coef_"):
            return []
        row = vec.transform([text])
        if row.nnz == 0:
            return []
        names = vec.get_feature_names_out()
        coefs = clf.coef_[0]
        items = []
        for idx, val in zip(row.indices, row.data):
            contrib = float(val * coefs[idx])
            items.append({"term": str(names[idx]), "contribution": round(contrib, 4)})
        items.sort(key=lambda x: abs(float(x["contribution"])), reverse=True)
        return items[:top_k]
    except Exception:
        return []


def score_dispatch_text(text: str, scenario_id: str = "astana_expo") -> dict[str, Any]:
    """Run MLflow champion classifier + QYRAN RadioRepair-v2 + optional local mDeBERTa NLI."""
    model, source = get_model()
    scenario = SCENARIOS.get(scenario_id, SCENARIOS["astana_expo"])

    # 1. QYRAN Kazakh/Russian RadioRepair & Spatial NER
    nli_res = neural_bridge.classify_nli(text) if os.getenv("QYRAN_ENABLE_NEURAL", "0") == "1" else {"available": False}
    intel = extract_operational_intelligence(
        text,
        "auto",
        scenario,
        nli_result=nli_res if nli_res.get("available") else None,
    )

    # 2. Trained MLflow sklearn classifier (on repaired/input text)
    # Note: MLflow model was trained on English disaster corpus; compute exact raw prediction honestly.
    series = pd.Series([intel["repaired_text"] or text])
    pred = int(model.predict(series)[0])
    prob = float(model.predict_proba(series)[0][1])
    top_terms = explain_text_contributions(model, intel["repaired_text"] or text)

    has_cyrillic = any("\u0400" <= ch <= "\u04ff" for ch in text)
    return {
        "prediction": pred,
        "priority_label": "P1 CRITICAL DISPATCH" if pred == 1 else "Routine / Non-Critical (0)",
        "probability": round(prob, 4),
        "model_source": source,
        "text_script": "cyrillic_kk_ru" if has_cyrillic else "latin_en",
        "top_contributing_terms": top_terms,
        "qyran_nlp": {
            "repaired_text": intel["repaired_text"],
            "repaired_count": intel["repaired_count"],
            "diffs": intel["diffs"],
            "kind": intel["kind"],
            "kind_label_ru": intel["kind_label_ru"],
            "operational_priority": f"P{intel['priority']}",
            "from_callsign": intel["from_callsign"],
            "to_callsign": intel["to_callsign"],
            "location_label": intel["location_label"],
            "square": intel["square"],
            "floor": intel["floor"],
            "needed_services": intel["needed_services"],
            "recommended_action_ru": intel["recommended_action_ru"],
            "xai_factors": intel["xai_factors"],
        },
        "neural_nli": nli_res,
    }


class PredictTextRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=2,
        json_schema_extra={
            "example": "Urgent: severe fire and electrical smoke reported on second floor, trapped people need rescue"
        },
    )
    scenario_id: str = Field(default="astana_expo", json_schema_extra={"example": "astana_expo"})


@app.get("/")
def home() -> dict[str, Any]:
    _, source = get_model()
    return {
        "message": "ML API is running",
        "service": "QYRAN Dispatch Classification & Multimodal Triage (SIS-3)",
        "model_source": source,
        "neural_bridge": neural_bridge.status(),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    _, source = get_model()
    return {
        "status": "ok",
        "model_source": source,
        "scenarios_loaded": list(SCENARIOS.keys()),
        "neural": neural_bridge.status(),
    }


@app.get("/scenarios")
def list_scenarios() -> dict[str, Any]:
    out = {}
    for sid, sc in SCENARIOS.items():
        out[sid] = {
            "title_ru": sc["title_ru"],
            "clips": [
                {
                    "id": c["id"],
                    "filename": c["filename"],
                    "from": c["from"],
                    "to": c["to"],
                    "lang": c["lang"],
                    "reference": c["reference"],
                }
                for c in sc["clips"]
            ],
        }
    return out


@app.post("/predict")
def predict(req: PredictTextRequest) -> dict[str, Any]:
    return score_dispatch_text(req.text, scenario_id=req.scenario_id)


@app.post("/predict/audio")
async def predict_audio(
    file: UploadFile | None = File(default=None),
    scenario_id: str = Form(default="astana_expo"),
    clip_id: str | None = Form(default=None),
    transcript: str = Form(default=""),
    apply_radio_filter: bool = Form(default=False),
) -> dict[str, Any]:
    """Run real QYRAN Audio DSP (+ optional radio filter & Whisper ASR) and dispatch scoring."""
    sc = SCENARIOS.get(scenario_id, SCENARIOS["astana_expo"])
    used_text = transcript.strip()
    transcript_source = "user_provided"

    if file is not None:
        raw_bytes = await file.read()
        suffix = Path(file.filename or "audio.wav").suffix.lower() or ".wav"
        if suffix == ".wav":
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                tmp.write(raw_bytes)
                tmp.flush()
                sr, samples = load_wav_16k(Path(tmp.name))
        else:
            sr, samples = decode_to_16k_mono(raw_bytes, suffix=suffix)
        audio_label = file.filename or "uploaded_audio"
    elif clip_id:
        clip_meta = next((c for c in sc["clips"] if c["id"] == clip_id), None)
        if not clip_meta:
            raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found in '{scenario_id}'")
        wav_path = SCENARIOS_DIR / scenario_id / clip_meta["filename"]
        sr, samples = load_wav_16k(wav_path)
        audio_label = f"{scenario_id}/{clip_meta['filename']}"
        if not used_text:
            used_text = clip_meta["reference"]
            transcript_source = "scenario_ground_truth"
    else:
        raise HTTPException(status_code=400, detail="Provide either an audio file upload or scenario_id + clip_id.")

    if apply_radio_filter:
        samples = apply_radio_degradation(samples, sr)

    dsp = analyze_audio(samples, sr, radio_filtered=apply_radio_filter)

    asr_res = {"available": False}
    if os.getenv("QYRAN_ENABLE_NEURAL", "0") == "1" and neural_bridge.torch_available:
        asr_res = neural_bridge.transcribe_audio(samples, sr)
        if asr_res.get("available") and asr_res.get("raw_text"):
            used_text = asr_res["raw_text"]
            transcript_source = f"whisper_live ({asr_res['device']})"

    # Real FFT spectral features
    fft_mag = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr) if len(samples) else np.array([0.0])
    spectral_centroid_hz = round(float(np.sum(freqs * fft_mag) / (np.sum(fft_mag) + 1e-9)), 1)
    zcr = round(float(np.mean(np.abs(np.diff(np.signbit(samples))))), 4) if len(samples) > 1 else 0.0

    scoring = score_dispatch_text(used_text, scenario_id=scenario_id) if used_text else None
    return {
        "audio_source": audio_label,
        "transcript_used": used_text,
        "transcript_source": transcript_source,
        "dsp": {
            "sample_rate_hz": dsp.sample_rate,
            "duration_sec": dsp.duration_sec,
            "rms_db": dsp.rms_db,
            "snr_db": dsp.snr_db,
            "voice_activity_ratio": dsp.voice_activity_ratio,
            "spectral_centroid_hz": spectral_centroid_hz,
            "zero_crossing_rate": zcr,
            "radio_filtered_300_3400hz": dsp.radio_filtered,
            "waveform": dsp.waveform,
        },
        "asr": asr_res,
        "dispatch_analysis": scoring,
    }


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)) -> dict[str, Any]:
    """Run QYRAN Edge Vision chromatic/thermal fire and smoke analyzer on uploaded frame."""
    raw_bytes = await file.read()
    try:
        return analyze_frame_bytes(raw_bytes, filename=file.filename or "frame.jpg")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")
