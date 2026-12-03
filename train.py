"""Train QYRAN Emergency Dispatch Classifier on real disaster response corpus + real WAV audit.

Dataset source: Appen / Figure Eight Disaster Response Messages (nataliaElv/disaster_response_messages)
- Training set: data/disaster_messages_train.csv (21,045 real labeled messages)
- Held-out test set: data/disaster_messages_test.csv (2,628 real labeled messages)
Plus real acoustic & NLP benchmark audit across 18 QYRAN radio WAV recordings
(data/scenarios/astana_expo & data/scenarios/almaty_zenkova).

Zero synthetic random data is generated anywhere in this pipeline.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from qyran_core.audio_dsp import analyze_audio, load_wav_16k
from qyran_core.nlp_engine import extract_operational_intelligence
from qyran_core.scenarios import SCENARIOS_DIR, build_scenarios

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
TRAIN_CSV = DATA_DIR / "disaster_messages_train.csv"
TEST_CSV = DATA_DIR / "disaster_messages_test.csv"
EXPERIMENT_NAME = "qyran_dispatch_classification"
REGISTERED_MODEL_NAME = "qyran-dispatch-classifier"

CRITICAL_DISPATCH_COLUMNS = [
    "fire",
    "medical_help",
    "hospitals",
    "search_and_rescue",
    "security",
    "military",
    "electricity",
    "buildings",
    "missing_people",
    "death",
]


def load_real_dataset(csv_path: Path) -> pd.DataFrame:
    """Load real labeled disaster response messages and construct deterministic P1 triage target."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing real dataset file {csv_path}. Run data download step first."
        )
    df = pd.read_csv(csv_path, low_memory=False)
    df = df.dropna(subset=["message"]).copy()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["message"].str.len() > 3].reset_index(drop=True)
    df["is_p1_critical"] = (df[CRITICAL_DISPATCH_COLUMNS].fillna(0).sum(axis=1) > 0).astype(int)
    return df


def audit_real_qyran_wav_scenarios() -> dict:
    """Scan all bundled real Astana EXPO & Almaty Zenkova WAV clips with QYRAN DSP & NLP."""
    scenarios = build_scenarios()
    clip_records = []
    for sid, sc in scenarios.items():
        for clip in sc["clips"]:
            wav_path = SCENARIOS_DIR / sid / clip["filename"]
            if not wav_path.exists():
                continue
            sr, samples = load_wav_16k(wav_path)
            dsp = analyze_audio(samples, sr, radio_filtered=True)
            intel = extract_operational_intelligence(
                clip["reference"],
                clip["lang"],
                sc,
                asr_confidence=0.92,
                snr_db=dsp.snr_db,
                hint_from=clip["from"],
                hint_to=clip["to"],
                clip_id=clip["id"],
            )
            clip_records.append({
                "scenario": sid,
                "clip_id": clip["id"],
                "lang": clip["lang"],
                "duration_sec": dsp.duration_sec,
                "rms_db": dsp.rms_db,
                "snr_db": dsp.snr_db,
                "voice_activity_ratio": dsp.voice_activity_ratio,
                "detected_kind": intel["kind"],
                "priority": intel["priority"],
                "location": intel["location_label"],
                "services": intel["needed_services"],
            })

    return {
        "total_wav_clips": len(clip_records),
        "p1_clips": sum(1 for c in clip_records if c["priority"] == 1),
        "mean_snr_db": round(float(np.mean([c["snr_db"] for c in clip_records])), 2) if clip_records else 0.0,
        "mean_rms_db": round(float(np.mean([c["rms_db"] for c in clip_records])), 2) if clip_records else 0.0,
        "clips": clip_records,
    }


def _save_plots(
    run_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    roc_auc: float,
    out_dir: Path,
) -> tuple[Path, Path]:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=130)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Routine / Info (0)", "P1 Critical (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {run_name}")
    fig.tight_layout()
    cm_path = out_dir / f"{run_name}_confusion_matrix.png"
    fig.savefig(cm_path)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=130)
    ax.plot(fpr, tpr, label=f"{run_name} (AUC = {roc_auc:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve - {run_name}")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    roc_path = out_dir / f"{run_name}_roc_curve.png"
    fig.savefig(roc_path)
    plt.close(fig)
    return cm_path, roc_path


def _save_top_tfidf_plot(pipeline: Pipeline, out_path: Path, top_k: int = 15) -> list[dict]:
    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return []
    names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    top_pos_idx = np.argsort(coefs)[-top_k:]
    top_neg_idx = np.argsort(coefs)[:top_k]

    sel_idx = np.concatenate([top_neg_idx, top_pos_idx])
    sel_words = names[sel_idx]
    sel_vals = coefs[sel_idx]

    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=130)
    colors = ["#2b6cb0" if v < 0 else "#c53030" for v in sel_vals]
    ax.barh(range(len(sel_words)), sel_vals, color=colors)
    ax.set_yticks(range(len(sel_words)))
    ax.set_yticklabels(sel_words, fontsize=8)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Learned Log-Odds Coefficient")
    ax.set_title("Top Learned TF-IDF Predictors (Critical Emergency vs Non-Critical)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return [
        {"term": str(names[i]), "weight": round(float(coefs[i]), 4)}
        for i in reversed(top_pos_idx)
    ]


def main() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    # Reset local MLflow store on clean rebuild so only real experiments exist
    mlflow_db = ROOT / "mlflow.db"
    mlruns_dir = ROOT / "mlruns"
    if mlflow_db.exists():
        mlflow_db.unlink()
    if mlruns_dir.exists():
        shutil.rmtree(mlruns_dir)

    train_df = load_real_dataset(TRAIN_CSV)
    test_df = load_real_dataset(TEST_CSV)
    X_train, y_train = train_df["message"], train_df["is_p1_critical"]
    X_test, y_test = test_df["message"], test_df["is_p1_critical"]

    scenarios_audit = audit_real_qyran_wav_scenarios()
    audit_path = ARTIFACTS_DIR / "qyran_scenarios_audit.json"
    audit_path.write_text(json.dumps(scenarios_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db}")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=f"sqlite:///{mlflow_db}")

    candidates = [
        (
            "tfidf_logreg_balanced",
            Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=35000, sublinear_tf=True, min_df=2)),
                ("clf", LogisticRegression(alpha=0.5, class_weight="balanced", max_iter=1000, random_state=42)),
            ]),
            {"model_type": "LogisticRegression", "alpha": 0.5, "ngram_range": "(1, 2)", "max_features": 35000, "class_weight": "balanced"},
        ),
        (
            "tfidf_sgd_logloss",
            Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=35000, sublinear_tf=True, min_df=2)),
                ("clf", SGDClassifier(loss="log_loss", alpha=1e-4, class_weight="balanced", max_iter=1000, random_state=42)),
            ]),
            {"model_type": "SGDClassifier_LogLoss", "alpha": 1e-4, "ngram_range": "(1, 2)", "max_features": 35000, "class_weight": "balanced"},
        ),
        (
            "tfidf_svd_random_forest",
            Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, min_df=2)),
                ("svd", TruncatedSVD(n_components=80, random_state=42)),
                ("clf", RandomForestClassifier(n_estimators=80, max_depth=10, class_weight="balanced", n_jobs=-1, random_state=42)),
            ]),
            {"model_type": "TruncatedSVD_RandomForest", "n_components": 80, "n_estimators": 80, "max_depth": 10, "class_weight": "balanced"},
        ),
    ]

    best_score = -1.0
    best_pipeline = None
    best_version = None
    best_run_name = None
    top_terms = []
    runs_summary = []

    for run_name, pipeline, params in candidates:
        with mlflow.start_run(run_name=run_name) as run:
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred)), 4),
                "recall": round(float(recall_score(y_test, y_pred)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            }

            mlflow.log_params({
                **params,
                "dataset": "Appen_Disaster_Response_Messages",
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "train_p1_rate": round(float(y_train.mean()), 4),
                "test_p1_rate": round(float(y_test.mean()), 4),
                "qyran_wav_clips": scenarios_audit["total_wav_clips"],
            })
            mlflow.log_metrics(metrics)

            cm_png, roc_png = _save_plots(run_name, y_test.to_numpy(), y_pred, y_prob, metrics["roc_auc"], ARTIFACTS_DIR)
            cls_rep = classification_report(y_test, y_pred, output_dict=True)
            rep_path = ARTIFACTS_DIR / f"{run_name}_report.json"
            rep_path.write_text(json.dumps(cls_rep, indent=2), encoding="utf-8")

            run_model_file = ARTIFACTS_DIR / f"{run_name}_model.joblib"
            joblib.dump(pipeline, run_model_file)
            mlflow.log_artifact(str(run_model_file))
            mlflow.log_artifact(str(cm_png))
            mlflow.log_artifact(str(roc_png))
            mlflow.log_artifact(str(rep_path))
            mlflow.log_artifact(str(audit_path))

            if hasattr(pipeline.named_steps.get("clf"), "coef_") and run_name == "tfidf_logreg_balanced":
                feat_png = ARTIFACTS_DIR / "top_tfidf_features.png"
                top_terms = _save_top_tfidf_plot(pipeline, feat_png)
                mlflow.log_artifact(str(feat_png))

            mv = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                registered_model_name=REGISTERED_MODEL_NAME,
                serialization_format="cloudpickle",
                pip_requirements=["scikit-learn", "numpy", "pandas", "scipy"],
            )
            run_model_file.unlink(missing_ok=True)
            # Track version order
            versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
            matching = [v for v in versions if v.run_id == run.info.run_id]
            ver = str(max(int(v.version) for v in matching)) if matching else "1"

            print(f"[{run_name}] version={ver} | metrics={metrics}")
            runs_summary.append({
                "run_id": run.info.run_id,
                "run_name": run_name,
                "version": ver,
                **metrics,
            })

            if metrics["roc_auc"] > best_score:
                best_score = metrics["roc_auc"]
                best_pipeline = pipeline
                best_version = ver
                best_run_name = run_name

    # Persist winning champion artifact & alias in MLflow Model Registry
    if best_pipeline is not None and best_version is not None:
        joblib.dump(best_pipeline, ROOT / "model.joblib")
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", best_version)
        shutil.copy2(ARTIFACTS_DIR / f"{best_run_name}_confusion_matrix.png", ARTIFACTS_DIR / "champion_confusion_matrix.png")
        shutil.copy2(ARTIFACTS_DIR / f"{best_run_name}_roc_curve.png", ARTIFACTS_DIR / "champion_roc_curve.png")

    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "registered_model_name": REGISTERED_MODEL_NAME,
        "champion_version": best_version,
        "champion_run_name": best_run_name,
        "dataset_source": "nataliaElv/disaster_response_messages (Appen/Figure Eight, 23,673 non-empty messages across train+test)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "qyran_wav_clips_audited": scenarios_audit["total_wav_clips"],
        "top_positive_terms": top_terms,
        "runs": runs_summary,
    }
    (ROOT / "mlflow_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Champion registered: {REGISTERED_MODEL_NAME}@champion -> v{best_version} ({best_run_name}, AUC={best_score})")
    return summary


if __name__ == "__main__":
    main()
