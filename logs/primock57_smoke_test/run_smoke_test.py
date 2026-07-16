"""
Minimal PriMock57 smoke test for the ASR pipeline using Whisper-medium.

Scope:
- 1 consultation (day1_consultation01), doctor channel only
- First 60 seconds of audio (CPU-bound minimal evidence run)
- Whisper-medium via HuggingFace transformers pipeline (chunked)
- Reference transcript built from the doctor TextGrid intervals within the slice
- WER and CER computed via jiwer with whisper_normalizer.EnglishTextNormalizer
- MC-WER intentionally skipped (scispaCy/UMLS linker would require extra heavy
  downloads; documented as a fallback in the report)
"""

import json
import os
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import textgrid
import torch
from jiwer import cer, wer
from transformers import pipeline
from whisper_normalizer.english import EnglishTextNormalizer

ROOT = Path(__file__).resolve().parent
PRIMOCK = ROOT / "primock57"
OUT = ROOT / os.environ.get("SMOKE_OUTPUT_SUBDIR", ".")
OUT.mkdir(exist_ok=True, parents=True)

CONSULTATION = "day1_consultation01"
SLICE_SECONDS = 60.0
TARGET_SR = 16000
MODEL_ID = "openai/whisper-medium"

doctor_wav = PRIMOCK / "audio" / f"{CONSULTATION}_doctor.wav"
doctor_tg = PRIMOCK / "transcripts" / f"{CONSULTATION}_doctor.TextGrid"

trimmed_wav = OUT / f"{CONSULTATION}_doctor_first60s.wav"
ref_path = OUT / f"{CONSULTATION}_doctor_first60s_reference.txt"
pred_path = OUT / f"{CONSULTATION}_doctor_first60s_prediction.txt"
manifest_path = OUT / "manifest.csv"
metrics_path = OUT / "metrics.json"

log_lines = []


def log(msg):
    print(msg, flush=True)
    log_lines.append(msg)


def trim_audio():
    audio, sr = librosa.load(str(doctor_wav), sr=TARGET_SR, mono=True)
    duration_full = len(audio) / sr
    n_samples = int(SLICE_SECONDS * sr)
    audio_trimmed = audio[:n_samples].astype(np.float32)
    duration_trimmed = len(audio_trimmed) / sr
    sf.write(str(trimmed_wav), audio_trimmed, sr)
    log(f"Trimmed audio: {trimmed_wav} ({duration_trimmed:.2f}s of {duration_full:.2f}s, sr={sr})")
    return audio_trimmed, sr, duration_trimmed


def build_reference_from_textgrid():
    tg = textgrid.TextGrid.fromFile(str(doctor_tg))
    pieces = []
    for tier in tg.tiers:
        for interval in tier:
            if interval.maxTime <= 0:
                continue
            if interval.minTime >= SLICE_SECONDS:
                continue
            text = (interval.mark or "").strip()
            if not text:
                continue
            pieces.append((float(interval.minTime), text))
    pieces.sort(key=lambda x: x[0])
    reference = " ".join(p[1] for p in pieces).strip()
    ref_path.write_text(reference + "\n", encoding="utf-8")
    log(f"Reference transcript written: {ref_path} ({len(reference)} chars, {len(pieces)} intervals)")
    return reference


def run_whisper_medium(audio, sr):
    device = "cpu"
    dtype = torch.float32
    log(f"Loading {MODEL_ID} on device={device}, dtype={dtype}")
    asr = pipeline(
        "automatic-speech-recognition",
        model=MODEL_ID,
        device=-1,
        dtype=dtype,
        chunk_length_s=20,
        stride_length_s=5,
        generate_kwargs={"language": "english", "task": "transcribe"},
    )
    t0 = time.time()
    out = asr({"raw": audio, "sampling_rate": sr})
    elapsed = time.time() - t0
    prediction = out["text"].strip()
    pred_path.write_text(prediction + "\n", encoding="utf-8")
    log(f"Whisper-medium prediction written: {pred_path} ({len(prediction)} chars; inference {elapsed:.1f}s)")
    return prediction, elapsed


def compute_metrics(reference, prediction):
    norm = EnglishTextNormalizer()
    ref_norm = norm(reference)
    pred_norm = norm(prediction)
    metrics = {
        "wer_raw": wer(reference, prediction),
        "cer_raw": cer(reference, prediction),
        "wer_normalised": wer(ref_norm, pred_norm),
        "cer_normalised": cer(ref_norm, pred_norm),
        "ref_word_count_raw": len(reference.split()),
        "pred_word_count_raw": len(prediction.split()),
        "ref_word_count_normalised": len(ref_norm.split()),
        "pred_word_count_normalised": len(pred_norm.split()),
    }
    return metrics, ref_norm, pred_norm


def main():
    log(f"=== PriMock57 smoke test (single consultation, single channel) ===")
    log(f"Consultation: {CONSULTATION}")
    log(f"Audio source: {doctor_wav}")
    log(f"TextGrid source: {doctor_tg}")
    log(f"Slice: first {SLICE_SECONDS:.0f} seconds")
    log(f"Model: {MODEL_ID}")

    audio, sr, duration_trimmed = trim_audio()
    reference = build_reference_from_textgrid()
    prediction, infer_time = run_whisper_medium(audio, sr)
    metrics, ref_norm, pred_norm = compute_metrics(reference, prediction)

    pd.DataFrame(
        [
            {
                "audio": str(trimmed_wav),
                "label": reference,
                "duration": duration_trimmed,
                "model": MODEL_ID,
                "prediction": prediction,
            }
        ]
    ).to_csv(manifest_path, index=False)
    log(f"Manifest written: {manifest_path}")

    metrics_full = {
        "consultation": CONSULTATION,
        "channel": "doctor",
        "model": MODEL_ID,
        "slice_seconds": SLICE_SECONDS,
        "duration_trimmed_s": duration_trimmed,
        "inference_time_s": infer_time,
        "rtf": infer_time / duration_trimmed if duration_trimmed > 0 else None,
        **metrics,
        "reference_normalised": ref_norm,
        "prediction_normalised": pred_norm,
    }
    metrics_path.write_text(json.dumps(metrics_full, indent=2), encoding="utf-8")
    log(f"Metrics written: {metrics_path}")
    log(json.dumps({k: v for k, v in metrics_full.items() if not isinstance(v, str) or k in ("model",)}, indent=2))


if __name__ == "__main__":
    try:
        main()
    finally:
        (OUT / "04_run.log").write_text("\n".join(log_lines), encoding="utf-8")
