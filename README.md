# QYRAN: Emergency Dispatch Triage & Audio/Vision ML Pipeline (SIS-3)

**Author:** Yeraly Abutalifuly (KBTU · ID `24B030973`)  
**Course:** Machine Learning · SIS-3 (Extension of Practical Task 6 with MLflow + Streamlit + Docker)  
**Upstream Startup Project:** [`overloooooord/qyran`](https://github.com/overloooooord/qyran)

---

## Overview

`qyran-ml-sis3` turns the **QYRAN** on-premise emergency voice-to-intelligence platform into a full, reproducible MLOps system with **zero synthetic random training data**:

1. **Real Labeled Training Data (`data/`):**
   - **Appen / Figure Eight Disaster Response Messages** (`disaster_messages_train.csv`: `21,045` real training rows; `disaster_messages_test.csv`: `2,628` held-out test rows). Binary `is_p1_critical` labels critical life-safety & infrastructure dispatches (`fire`, `medical_help`, `hospitals`, `search_and_rescue`, `security`, `military`, `electricity`, `buildings`, `missing_people`, `death`).
   - **Real QYRAN 16 kHz Radio Scenarios (`data/scenarios/`):** all **18 real `.wav` emergency radio clips** from Astana EXPO (`a01.wav` to `a08.wav`) and Almaty Zenkova (`t01.wav` to `t10.wav`), bundled directly with Kazakh/Russian transcripts and coordinates.
2. **Real QYRAN Signal & NLP Engine (`qyran_core/`):**
   - `audio_dsp.py`: 16 kHz conversion (`ffmpeg`), 300-3400 Hz VHF radio bandpass (`scipy.signal.butter`), SNR dB, RMS dBFS, VAD ratio, spectral centroid, zero-crossing rate, 64-bin waveform.
   - `nlp_engine.py`: `QYRAN-RadioRepair-v2` word-diff correction for Kazakh/Russian radio distortion + bilingual Spatial NER (`callsign`, `kind`, `P1` to `P4`, `location`, `square`, `floor`, `altitude`, `needed_services`, XAI).
   - `vision_engine.py`: on-premise chromatic/thermal fire and smoke detection for CCTV/drone frames.
   - `neural_bridge.py`: optional local `openai/whisper-large-v3-turbo` ASR and `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` NLI bridge when CUDA/Transformers weights are present locally.
3. **MLflow Experiment Tracking & Model Registry (`train.py`):**
   - Audits all 18 QYRAN WAV files (`qyran_scenarios_audit.json`).
   - Trains and compares **3 ML pipelines** on the real held-out test split (`tfidf_logreg_balanced`, `tfidf_sgd_logloss`, `tfidf_svd_random_forest`).
   - Logs hyperparameters, `accuracy`, `f1_score`, `precision`, `recall`, `roc_auc`, confusion matrices, ROC curves, top learned TF-IDF weight plots, and `model.joblib`.
   - Registers **`qyran-dispatch-classifier`** (`v1` to `v3`) in SQLite-backed MLflow Registry and tags `@champion`.
4. **FastAPI + Streamlit + Docker Compose (`main.py`, `app.py`, `Dockerfile`, `docker-compose.yaml`):**
   - `GET /`, `GET /health`, `GET /scenarios`
   - `POST /predict` (loads `models:/qyran-dispatch-classifier@champion` + token contributions + QYRAN Spatial NER)
   - `POST /predict/audio` (live WAV/MP3 upload or bundled Astana/Almaty clip analysis)
   - `POST /predict/image` (Edge Vision fire/smoke frame verification)

---

## Project Structure

```text
qyran-ml-sis3/
├── qyran_core/
│   ├── audio_dsp.py            # 16 kHz DSP, Butterworth radio passband, SNR/VAD
│   ├── config.py               # Relative paths + Kazakhstan AI Law No. 230-VIII profile
│   ├── neural_bridge.py        # Optional local Whisper v3 Turbo & mDeBERTa-v3 CUDA/CPU bridge
│   ├── nlp_engine.py           # RadioRepair-v2, word diffs, KK/RU Spatial NER & XAI
│   ├── scenarios.py            # Astana EXPO & Almaty Zenkova registry
│   └── vision_engine.py        # On-premise chromatic fire/smoke image detector
├── data/
│   ├── disaster_messages_train.csv   # 21,045 real labeled disaster messages
│   ├── disaster_messages_test.csv    # 2,628 held-out test messages
│   └── scenarios/                    # 18 real QYRAN WAV recordings + transcripts + routes
├── train.py                    # Multi-run MLflow experiment + Registry @champion promotion
├── main.py                     # FastAPI inference API (text, WAV audio, camera image)
├── app.py                      # 4-tab Streamlit UI
├── mlflow_summary.json         # Latest MLflow metrics & registered model summary
├── artifacts/                  # Confusion matrices, ROC curves, top TF-IDF weights, WAV audit
├── tests/test_qyran_sis3.py    # Automated pytest integration suite
├── Dockerfile
└── docker-compose.yaml         # Orchestrates mlflow + api + frontend
```

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# 1. Train models on real data & populate MLflow Model Registry
python train.py

# 2. Launch services in separate terminals (or Docker Compose)
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
uvicorn main:app --host 127.0.0.1 --port 8000
streamlit run app.py --server.port 8501

# 3. Verify test suite
pytest -v
```

### Docker Compose

```bash
docker compose up --build
```
