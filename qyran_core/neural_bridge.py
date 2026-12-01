"""Optional On-Premise Neural Bridge: Whisper Large v3 Turbo + mDeBERTa-v3 NLI (CUDA/CPU).

Includes QYRAN's anti-hallucination KK/RU dual-hypothesis Whisper rescoring so static/radio
interference never collapses into subtitle hallucinations like 'Продолжение следует...'.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any

from .config import NLI_MODEL_ID, WHISPER_LOCAL_ONLY, WHISPER_MODEL_ID

logger = logging.getLogger("qyran.neural")

HALLUCINATION_RE = re.compile(
    "|".join([
        r"продолжение следует",
        r"субтитры\s+(?:сделал|создавал|подготовил|добавил)",
        r"спасибо\s+за\s+просмотр",
        r"подписывайтесь\s+на\s+канал",
        r"редактор\s+субтитров",
        r"thank you for watching",
        r"please subscribe",
        r"^\s*[\.\,\-\!\?\…\s]+$",
    ]),
    re.IGNORECASE,
)

NLI_CLASSES: list[tuple[str, str, str]] = [
    ("drone", "БПЛА / Дрон", "беспилотник, квадрокоптер или летающий дрон в воздухе"),
    ("fire_smoke", "Пожар / Дым", "пожар, огонь, возгорание, пламя, дым или запах гари"),
    ("infrastructure", "Авария инфраструктуры", "авария электросети, подстанции, скачок напряжения, утечка газа или хладагента"),
    ("casualties", "Пострадавшие / 103", "раненые или пострадавшие люди, потеря сознания, нужна скорая медицинская помощь"),
    ("crowd", "Скопление людей", "большое скопление людей, толпа или массовое собрание, нужна полиция"),
    ("armed", "Угроза безопасности", "вооруженные люди, нападение, стрельба или заложники в здании"),
    ("neutralized", "Отбой / Локализовано", "угроза устранена, пожар потушен или локализован, дрон посажен, отбой тревоги"),
]


def _is_hallucination(text: str, duration_sec: float) -> bool:
    cleaned = (text or "").strip()
    if not cleaned or HALLUCINATION_RE.search(cleaned):
        return True
    words = re.findall(r"[\wӘәІіҢңҒғҮүҰұҚқӨөҺһ]+", cleaned)
    if duration_sec >= 4.0 and len(words) <= 2:
        return True
    if len(words) >= 6 and len(set(w.lower() for w in words)) <= 2:
        return True
    return False


class NeuralBridge:
    """Lazy wrapper around cached local Whisper ASR & mDeBERTa-v3 Zero-Shot NLI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.torch_available = False
        self.device = "cpu"
        self.gpu_name: str | None = None
        self.load_error: str | None = None
        self._nli_tok = None
        self._nli_model = None
        self._ent_idx = 0
        self._con_idx = 2
        self._asr_proc = None
        self._asr_model = None

        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            self.torch_available = True
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            if self.device == "cuda":
                self.gpu_name = torch.cuda.get_device_name(0)
        except Exception as exc:
            self.load_error = f"Lightweight sklearn/DSP mode ({exc})"

    def status(self) -> dict[str, Any]:
        return {
            "torch_available": self.torch_available,
            "device": self.device,
            "gpu_name": self.gpu_name,
            "nli_model_id": NLI_MODEL_ID,
            "whisper_model_id": WHISPER_MODEL_ID,
            "nli_loaded": self._nli_model is not None,
            "asr_loaded": self._asr_model is not None,
            "note": self.load_error or "Ready for on-premise CUDA/CPU inference",
        }

    def classify_nli(self, text: str) -> dict[str, Any]:
        if not self.torch_available or not (text or "").strip():
            return {"available": False, "reason": self.load_error or "Torch not installed in this container"}
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            with self._lock:
                if self._nli_model is None:
                    dtype = torch.float16 if self.device == "cuda" else torch.float32
                    self._nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL_ID, local_files_only=WHISPER_LOCAL_ONLY)
                    self._nli_model = (
                        AutoModelForSequenceClassification.from_pretrained(
                            NLI_MODEL_ID, dtype=dtype, local_files_only=WHISPER_LOCAL_ONLY
                        )
                        .to(self.device)
                        .eval()
                    )
                    id2label = getattr(self._nli_model.config, "id2label", {}) or {}
                    for k, v in id2label.items():
                        if "entail" in str(v).lower():
                            self._ent_idx = int(k)
                        elif "contra" in str(v).lower():
                            self._con_idx = int(k)

                t0 = time.perf_counter()
                premises = [text.strip()] * len(NLI_CLASSES)
                hyps = [f"В этом сообщении говорится про: {desc}." for _, _, desc in NLI_CLASSES]
                enc = self._nli_tok(premises, hyps, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    logits = self._nli_model(**enc).logits.float()
                margin = logits[:, self._ent_idx] - logits[:, self._con_idx]
                indep_probs = torch.sigmoid(margin).cpu().tolist()
                rel_probs = torch.softmax(margin * 0.55, dim=0).cpu().tolist()
                latency_ms = int(round((time.perf_counter() - t0) * 1000))

            ranked = [
                {
                    "kind": kind,
                    "label_ru": label_ru,
                    "prob": round(float(rel_probs[idx]), 4),
                    "entailment": round(float(indep_probs[idx]), 4),
                }
                for idx, (kind, label_ru, _) in enumerate(NLI_CLASSES)
            ]
            ranked.sort(key=lambda x: x["entailment"], reverse=True)
            top = ranked[0]
            return {
                "available": True,
                "model_id": NLI_MODEL_ID,
                "device": self.device,
                "latency_ms": latency_ms,
                "top_kind": top["kind"],
                "top_label_ru": top["label_ru"],
                "top_entailment": top["entailment"],
                "top_score": top["prob"],
                "scores": ranked,
            }
        except Exception as exc:
            return {"available": False, "reason": str(exc)}

    def _decode_once(self, feats, language: str | None = None) -> tuple[str, str, float]:
        import torch

        gen_kwargs: dict[str, Any] = {
            "task": "transcribe",
            "max_new_tokens": 180,
            "return_dict_in_generate": True,
            "output_scores": True,
            "no_repeat_ngram_size": 4,
        }
        if language in ("kk", "ru"):
            gen_kwargs["language"] = language

        with torch.no_grad():
            out = self._asr_model.generate(feats, **gen_kwargs)

        seq = out.sequences[0]
        lang_tok = self._asr_proc.tokenizer.decode([int(seq[1])]) if len(seq) > 1 else ""
        detected = "kk" if "kk" in lang_tok else ("ru" if "ru" in lang_tok else (language or "ru"))
        if language in ("kk", "ru"):
            detected = language

        text = self._asr_proc.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
        if out.scores:
            scores = torch.stack(out.scores, dim=1)[0]
            gen_tokens = seq[-scores.shape[0] :]
            probs = torch.softmax(scores.float(), dim=-1)
            tok_probs = probs[torch.arange(len(gen_tokens), device=probs.device), gen_tokens]
            conf = float(tok_probs.mean().item())
        else:
            conf = 0.80
        return text, detected, round(max(0.0, min(1.0, conf)), 3)

    def transcribe_audio(self, samples, sr: int = 16000) -> dict[str, Any]:
        if not self.torch_available:
            return {"available": False, "reason": self.load_error or "Whisper requires torch/transformers"}
        try:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            duration = max(0.05, len(samples) / float(sr))
            with self._lock:
                if self._asr_model is None:
                    dtype = torch.float16 if self.device == "cuda" else torch.float32
                    self._asr_proc = AutoProcessor.from_pretrained(WHISPER_MODEL_ID, local_files_only=WHISPER_LOCAL_ONLY)
                    self._asr_model = (
                        AutoModelForSpeechSeq2Seq.from_pretrained(
                            WHISPER_MODEL_ID, dtype=dtype, local_files_only=WHISPER_LOCAL_ONLY
                        )
                        .to(self.device)
                        .eval()
                    )
                    if getattr(self._asr_model, "generation_config", None) is not None:
                        self._asr_model.generation_config.max_length = None

                t0 = time.perf_counter()
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                inputs = self._asr_proc(samples, sampling_rate=sr, return_tensors="pt")
                feats = inputs.input_features.to(device=self.device, dtype=dtype)

                text, detected, conf = self._decode_once(feats, language=None)
                recovered = False
                rescore_note = None
                if _is_hallucination(text, duration) or detected not in ("kk", "ru"):
                    cand_kk = self._decode_once(feats, language="kk")
                    cand_ru = self._decode_once(feats, language="ru")
                    scored = []
                    for c_txt, c_lang, c_conf in (cand_kk, cand_ru):
                        pen = -0.5 if _is_hallucination(c_txt, duration) else 0.0
                        kk_chars = len(re.findall(r"[әіңғүұқөһӘІҢҒҮҰҚӨҺ]", c_txt))
                        bonus = 0.04 if (c_lang == "kk" and kk_chars >= 2) else 0.0
                        scored.append((c_conf + pen + bonus, c_txt, c_lang, c_conf))
                    scored.sort(key=lambda x: x[0], reverse=True)
                    _, best_txt, best_lang, best_conf = scored[0]
                    if not _is_hallucination(best_txt, duration):
                        rescore_note = f"Anti-hallucination rescore: recovered '{best_lang}' (raw auto was '{text[:28]}')"
                        text, detected, conf = best_txt, best_lang, best_conf
                        recovered = True

                latency_ms = int(round((time.perf_counter() - t0) * 1000))

            return {
                "available": True,
                "model_id": WHISPER_MODEL_ID,
                "device": self.device,
                "detected_lang": detected,
                "raw_text": text,
                "confidence": conf,
                "hallucination_recovered": recovered,
                "rescore_note": rescore_note,
                "latency_ms": latency_ms,
            }
        except Exception as exc:
            return {"available": False, "reason": str(exc)}
