"""Операторский интерфейс QYRAN (SIS-3): связь с FastAPI/MLflow и боевым QYRAN на GitHub."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from qyran_core.scenarios import SCENARIOS_DIR, build_scenarios

ROOT = Path(__file__).resolve().parent
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
QYRAN_UPSTREAM_URL = os.getenv("QYRAN_UPSTREAM_URL", "http://127.0.0.1:8090")

st.set_page_config(page_title="QYRAN · Диспетчерский классификатор", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 3.1rem; padding-bottom: 1.5rem; max-width: 1320px; }
    .q-bar {
        display: flex; align-items: center; justify-content: space-between;
        padding: 10px 14px; margin-bottom: 14px;
        background: #0e141f; border: 1px solid #233045; border-radius: 6px;
    }
    .q-title { font-size: 1.22rem; font-weight: 700; color: #eaf0f8; letter-spacing: 0.02em; }
    .q-sub { font-size: 0.84rem; color: #8fa0b8; }
    .q-badge {
        font-family: monospace; font-size: 0.78rem; color: #38bdf8;
        background: rgba(56, 189, 248, 0.12); border: 1px solid #233045;
        padding: 3px 8px; border-radius: 4px;
    }
    div[data-testid="stMetric"] {
        background: #0e141f; border: 1px solid #233045; border-radius: 6px; padding: 10px 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SCENARIOS = build_scenarios()
TEST_CSV = ROOT / "data" / "disaster_messages_test.csv"
ARTIFACTS_DIR = ROOT / "artifacts"


def check_upstream_qyran() -> dict | None:
    try:
        r = requests.get(f"{QYRAN_UPSTREAM_URL}/api/health", timeout=0.8)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


upstream = check_upstream_qyran()
upstream_badge = "QYRAN 2.0 :8090 ONLINE" if upstream else "QYRAN GitHub: overloooooord/qyran"

st.markdown(
    f"""
    <div class="q-bar">
      <div>
        <div class="q-title">QYRAN · Классификатор докладов ЧС и радиоперехвата</div>
        <div class="q-sub">Обучен на 21 045 сообщениях ЧС (Disaster Response) · радиоклипы Astana EXPO и Almaty Zenkova</div>
      </div>
      <div class="q-badge">{upstream_badge}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Контур системы")
    st.write(f"API сервиса: `{API_URL}`")
    st.write("Репозиторий ядра: [overloooooord/qyran](https://github.com/overloooooord/qyran)")
    if upstream:
        gpu_info = upstream.get("gpu") or {}
        st.success(f"Живой QYRAN 2.0 подключён ({gpu_info.get('gpu_name') or 'CPU'})")
        st.caption(f"Активный сценарий: `{upstream.get('active_scenario')}`")
    else:
        st.info("Автономный режим SIS-3. Чтобы пересылать доклады на 3D-карту, запусти `./run.sh` на порту 8090.")

    st.markdown("---")
    summary_file = ROOT / "mlflow_summary.json"
    if summary_file.exists():
        s_meta = json.loads(summary_file.read_text(encoding="utf-8"))
        st.write(f"Модель в реестре: `{s_meta['registered_model_name']}`")
        st.write(f"Активная версия: `v{s_meta['champion_version']}` (`@champion`)")
        st.write(f"Выборка: `{s_meta['train_rows']}` / `{s_meta['test_rows']}` строк")

tab_text, tab_audio, tab_vision, tab_mlflow = st.tabs([
    "Разбор доклада",
    "Радиоэфир WAV",
    "Кадр с камеры",
    "MLflow и метрики",
])


with tab_text:
    left, right = st.columns([1.15, 1.0], gap="large")
    with left:
        st.markdown("#### Входящий доклад")
        samples = {
            "Свой текст": "",
            "Тест ЧС (пожар и эвакуация, EN)": (
                "Urgent: severe electrical fire on second floor, thick smoke and people trapped inside."
            ),
            "Тест ЧС (пострадавшие, EN)": (
                "Several injured people after partial roof collapse, urgent ambulance and rescue needed."
            ),
            "Обычное сообщение (EN)": (
                "Weekly coordination schedule and weather bulletin updated for tomorrow morning."
            ),
            "QYRAN Астана a02 (KK, пожар C-2)": (
                "Орталық, мен Өрт-екі. ЭКСПО павильон С-2, екінші қабатта электр қалқанынан қою түтін шықты."
            ),
            "QYRAN Алматы t07 (RU, дым с шумом ASR)": (
                "Сумкар, я Арлан-три. Вижу дом на крыше, северо-восточный угол здания. Как поняли?"
            ),
        }
        chosen_sample = st.selectbox("Примеры из тестовой выборки или архива QYRAN", list(samples.keys()))

        if st.button("Случайная строка из test CSV"):
            if TEST_CSV.exists():
                df_t = pd.read_csv(TEST_CSV, low_memory=False).dropna(subset=["message"])
                st.session_state["dispatch_text"] = str(df_t.sample(1).iloc[0]["message"])

        initial_val = (
            st.session_state.get("dispatch_text", "Fire on the second floor of pavilion C2, smoke and injured staff need evacuation.")
            if chosen_sample == "Свой текст"
            else samples[chosen_sample]
        )
        msg_text = st.text_area("Текст сообщения или расшифровка рации", value=initial_val, height=130)
        scenario_id = st.selectbox("Привязка к карте", ["astana_expo", "almaty_zenkova"])

        c_btn1, c_btn2 = st.columns(2)
        with c_btn1:
            run_cls = st.button("Проверить через FastAPI", type="primary", use_container_width=True)
        with c_btn2:
            send_to_map = st.button(
                "На карту QYRAN (:8090)",
                disabled=not bool(upstream),
                use_container_width=True,
            )

        if run_cls:
            try:
                res = requests.post(
                    f"{API_URL}/predict",
                    json={"text": msg_text, "scenario_id": scenario_id},
                    timeout=10,
                )
                res.raise_for_status()
                st.session_state["last_text_result"] = res.json()
            except Exception as exc:
                st.error(f"Ошибка FastAPI ({API_URL}): {exc}")

        if send_to_map and upstream:
            try:
                r_up = requests.post(
                    f"{QYRAN_UPSTREAM_URL}/api/ingest/text",
                    json={"text": msg_text, "lang": "auto"},
                    timeout=10,
                )
                r_up.raise_for_status()
                st.success("Доклад передан в живой QYRAN 2.0 (смотри карту на порту 8090).")
            except Exception as exc:
                st.error(f"Ошибка отправки в QYRAN 2.0: {exc}")

    with right:
        st.markdown("#### Результат классификации")
        res = st.session_state.get("last_text_result")
        if res:
            nlp = res["qyran_nlp"]
            if res["text_script"] == "latin_en":
                if res["prediction"] == 1:
                    st.error(f"Критичный вызов P1 · вероятность {res['probability']:.1%}")
                else:
                    st.success(f"Штатное сообщение (0) · P(крит.) = {res['probability']:.1%}")
            else:
                st.warning(
                    f"Кириллический радиодоклад -> QYRAN NER: {nlp['operational_priority']} ({nlp['kind_label_ru']})"
                )

            st.caption(f"Источник модели: `{res['model_source']}`")
            st.write(f"**После RadioRepair-v2:** {nlp['repaired_text']} (исправлений: {nlp['repaired_count']})")
            st.write(f"**Объект:** {nlp['location_label']} | **Службы:** {', '.join(nlp['needed_services']) or 'Мониторинг'}")
            if nlp["recommended_action_ru"]:
                st.info(f"Рекомендация оператору: {nlp['recommended_action_ru']}")

            if res["top_contributing_terms"]:
                st.markdown("**Вклад слов в решение модели (TF-IDF веса)**")
                st.dataframe(pd.DataFrame(res["top_contributing_terms"]), use_container_width=True, hide_index=True)

            with st.expander("JSON-ответ API"):
                st.json(res)
        else:
            st.info("Выбери пример или введи текст слева и нажми «Проверить через FastAPI».")


with tab_audio:
    st.markdown("#### Реальные радиозаписи Astana EXPO и Almaty Zenkova (16 кГц)")
    c_a, c_b = st.columns([1.0, 1.2], gap="large")
    with c_a:
        aud_scen = st.selectbox("Сценарий", ["astana_expo", "almaty_zenkova"], key="aud_scen")
        clips = SCENARIOS[aud_scen]["clips"]
        clip_map = {f"{c['id']}.wav ({c['lang'].upper()} · {c['from']} -> {c['to']})": c for c in clips}
        chosen_lbl = st.selectbox("Запись из архива", list(clip_map.keys()))
        chosen_clip = clip_map[chosen_lbl]
        wav_path = SCENARIOS_DIR / aud_scen / chosen_clip["filename"]

        if wav_path.exists():
            st.audio(wav_path.read_bytes(), format="audio/wav")

        uploaded_wav = st.file_uploader("Или загрузи свой аудиофайл (.wav / .mp3 / .ogg)", type=["wav", "mp3", "ogg", "webm"])
        radio_filter = st.checkbox("Пропустить через радиофильтр 300-3400 Гц (Butterworth)", value=False)
        manual_asr = st.text_input(
            "Текст расшифровки (если Whisper на GPU выключен)",
            value="" if uploaded_wav else chosen_clip["reference"],
        )

        if st.button("Разобрать аудиосигнал", type="primary", use_container_width=True):
            try:
                if uploaded_wav is not None:
                    files = {"file": (uploaded_wav.name, uploaded_wav.getvalue())}
                    data = {"scenario_id": aud_scen, "transcript": manual_asr, "apply_radio_filter": str(radio_filter).lower()}
                    resp = requests.post(f"{API_URL}/predict/audio", files=files, data=data, timeout=20)
                else:
                    data = {
                        "scenario_id": aud_scen,
                        "clip_id": chosen_clip["id"],
                        "transcript": manual_asr,
                        "apply_radio_filter": str(radio_filter).lower(),
                    }
                    resp = requests.post(f"{API_URL}/predict/audio", data=data, timeout=20)
                resp.raise_for_status()
                st.session_state["last_audio_res"] = resp.json()
            except Exception as exc:
                st.error(f"Ошибка разбора аудио: {exc}")

    with c_b:
        ares = st.session_state.get("last_audio_res")
        if ares:
            dsp = ares["dsp"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Длительность", f"{dsp['duration_sec']} с")
            m2.metric("SNR", f"{dsp['snr_db']} дБ")
            m3.metric("RMS", f"{dsp['rms_db']} dBFS")
            m4.metric("Речь (VAD)", f"{dsp['voice_activity_ratio']:.0%}")

            st.write(f"Спектральный центроид: `{dsp['spectral_centroid_hz']} Гц` | ZCR: `{dsp['zero_crossing_rate']}`")
            st.bar_chart(pd.DataFrame({"амплитуда": dsp["waveform"]}), height=150)
            st.caption(f"Расшифровка ({ares['transcript_source']}): {ares['transcript_used']}")

            da = ares.get("dispatch_analysis")
            if da:
                nlp = da["qyran_nlp"]
                st.success(f"Тип: `{nlp['kind']}` · Приоритет: `{nlp['operational_priority']}` · Точка: {nlp['location_label']}")
                for f in nlp["xai_factors"]:
                    st.write(f"- {f}")
        else:
            st.info("Выбери клип или загрузи файл, затем нажми «Разобрать аудиосигнал».")


with tab_vision:
    st.markdown("#### Проверка кадра с камеры или дрона на огонь и дым")
    img_file = st.file_uploader("Выбери изображение (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if img_file is not None:
        v1, v2 = st.columns(2)
        with v1:
            st.image(img_file, caption=img_file.name, use_container_width=True)
        with v2:
            if st.button("Проверить кадр", type="primary"):
                try:
                    resp = requests.post(
                        f"{API_URL}/predict/image",
                        files={"file": (img_file.name, img_file.getvalue())},
                        timeout=15,
                    )
                    resp.raise_for_status()
                    vres = resp.json()
                    if vres["verdict"] == "ANOMALY_CONFIRMED":
                        st.error(f"Обнаружена аномалия: {vres['verdict']}")
                    else:
                        st.success(f"Кадр чистый: {vres['verdict']}")
                    st.metric("Площадь огня, %", vres["fire_area_pct"])
                    st.metric("Площадь задымления, %", vres["smoke_area_pct"])
                    st.json(vres)
                except Exception as exc:
                    st.error(f"Ошибка анализа изображения: {exc}")


with tab_mlflow:
    st.markdown("#### Эксперименты MLflow и графики оценки")
    summary_file = ROOT / "mlflow_summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Эксперимент", summary["experiment_name"])
        c2.metric("Реестр моделей", summary["registered_model_name"])
        c3.metric("Champion", f"v{summary['champion_version']} ({summary['champion_run_name']})")

        st.dataframe(
            pd.DataFrame(summary["runs"])[["run_name", "version", "accuracy", "f1_score", "precision", "recall", "roc_auc"]],
            use_container_width=True,
            hide_index=True,
        )

        p1, p2, p3 = st.columns(3)
        for col, fname, cap in [
            (p1, "champion_confusion_matrix.png", "Матрица ошибок (test)"),
            (p2, "champion_roc_curve.png", "ROC-кривая (test)"),
            (p3, "top_tfidf_features.png", "Топ весов слов TF-IDF"),
        ]:
            fp = ARTIFACTS_DIR / fname
            if fp.exists():
                col.image(str(fp), caption=cap, use_container_width=True)
    else:
        st.info("Запусти `python train.py`, чтобы заполнить MLflow.")
