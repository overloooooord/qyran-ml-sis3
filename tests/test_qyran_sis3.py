"""End-to-end automated verification for QYRAN Emergency Dispatch ML System (SIS-3)."""
from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from main import app

ROOT = Path(__file__).resolve().parent.parent
client = TestClient(app)


def test_real_datasets_and_wav_files_exist() -> None:
    train_csv = ROOT / "data" / "disaster_messages_train.csv"
    test_csv = ROOT / "data" / "disaster_messages_test.csv"
    assert train_csv.exists() and train_csv.stat().st_size > 1_000_000
    assert test_csv.exists() and test_csv.stat().st_size > 200_000
    wavs = list((ROOT / "data" / "scenarios").rglob("*.wav"))
    assert len(wavs) == 18


def test_health_and_scenarios_endpoints() -> None:
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["message"] == "ML API is running"
    assert (
        body["model_source"] == "local (model.joblib)"
        or "qyran-dispatch-classifier" in body["model_source"]
    )

    r_h = client.get("/health")
    assert r_h.status_code == 200
    assert r_h.json()["status"] == "ok"

    r_sc = client.get("/scenarios")
    assert r_sc.status_code == 200
    sc = r_sc.json()
    assert len(sc["astana_expo"]["clips"]) == 8
    assert len(sc["almaty_zenkova"]["clips"]) == 10


def test_predict_real_english_and_kazakh_dispatches() -> None:
    # Real emergency phrasing -> expect P1 Critical from trained TF-IDF MLflow model
    r_crit = client.post(
        "/predict",
        json={
            "text": "Urgent fire and heavy smoke on second floor, two injured victims trapped, need rescue and ambulance",
            "scenario_id": "astana_expo",
        },
    )
    assert r_crit.status_code == 200
    d_crit = r_crit.json()
    assert d_crit["prediction"] == 1
    assert d_crit["probability"] > 0.65
    assert len(d_crit["top_contributing_terms"]) > 0

    # Routine non-emergency text -> expect Routine (0)
    r_ok = client.post(
        "/predict",
        json={
            "text": "Thank you for sending the weekly schedule and weather forecast update for tomorrow.",
            "scenario_id": "astana_expo",
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["prediction"] == 0

    # Real distorted Kazakh radio ASR -> verify RadioRepair-v2 + Spatial NER
    r_kk = client.post(
        "/predict",
        json={
            "text": "Орталық, мен Өрт екі. Экспо павильон Сиекі екінші қабатта электр қалғаннан көйі түтіншіқті.",
            "scenario_id": "astana_expo",
        },
    )
    assert r_kk.status_code == 200
    nlp = r_kk.json()["qyran_nlp"]
    assert nlp["kind"] == "fire_smoke"
    assert nlp["operational_priority"] == "P1"
    assert nlp["repaired_count"] >= 2
    assert nlp["floor"] == 2
    assert "101 ДЧС" in nlp["needed_services"]


def test_predict_real_wav_audio_and_vision_endpoints() -> None:
    r_aud = client.post(
        "/predict/audio",
        data={"scenario_id": "astana_expo", "clip_id": "a02", "apply_radio_filter": "true"},
    )
    assert r_aud.status_code == 200
    da = r_aud.json()
    assert da["dsp"]["duration_sec"] > 5.0
    assert da["dsp"]["radio_filtered_300_3400hz"] is True
    assert len(da["dsp"]["waveform"]) == 64
    assert da["dispatch_analysis"]["qyran_nlp"]["kind"] == "fire_smoke"

    # Synthetic camera test frame with strong flame patch to verify Edge Vision chromatic detector
    img = Image.new("RGB", (320, 200), (40, 40, 40))
    for x in range(80, 180):
        for y in range(60, 140):
            img.putpixel((x, y), (245, 110, 20))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    r_img = client.post("/predict/image", files={"file": ("cam_test.jpg", buf.read(), "image/jpeg")})
    assert r_img.status_code == 200
    vi = r_img.json()
    assert vi["verdict"] == "ANOMALY_CONFIRMED"
    assert vi["fire_area_pct"] > 5.0
