#!/usr/bin/env python3
"""
Standalone timing probe for whisper-timestamped on PriMock57 Candidate A.

Outputs a concise runtime summary and writes the same full output to:
  timing_probe_results.txt
"""

from __future__ import annotations

import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "timing_probe_results.txt"
MODEL_CACHE = ROOT / ".whisper_cache"


def fmt_h(seconds: float) -> float:
    return seconds / 3600.0


def main() -> int:
    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    audio_path = ROOT / "logs" / "primock57_smoke_test" / "primock57" / "audio" / "day2_consultation09_patient.wav"
    if not audio_path.exists():
        emit(f"[FATAL] Candidate A audio not found: {audio_path}")
        RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 1

    try:
        import numpy as np
        import soundfile as sf
        import whisper_timestamped as whisper_ts
    except Exception as exc:  # pragma: no cover
        emit(f"[FATAL] import failure: {exc}")
        RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 1

    MODEL_CACHE.mkdir(parents=True, exist_ok=True)

    total_t0 = time.perf_counter()

    # Load with soundfile to avoid ffmpeg dependency; trim to exactly 5 minutes.
    audio_np, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1).astype(np.float32)
    if sr != 16000:
        emit(f"[FATAL] expected 16kHz audio for this probe, got {sr}Hz")
        RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 1

    target_sec = 300
    target_samples = sr * target_sec
    if len(audio_np) < target_samples:
        emit(f"[FATAL] audio too short for 5-min probe: {len(audio_np)/sr:.2f}s")
        RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 1
    audio_5m = audio_np[:target_samples]

    load_t0 = time.perf_counter()
    model = whisper_ts.load_model("large-v3", device="cpu", download_root=str(MODEL_CACHE))
    load_s = time.perf_counter() - load_t0

    tx_t0 = time.perf_counter()
    _ = whisper_ts.transcribe(
        model,
        audio_5m,
        language="en",
        verbose=False,
    )
    tx_s = time.perf_counter() - tx_t0
    total_s = time.perf_counter() - total_t0

    rtf = tx_s / float(target_sec)
    consult_45_h = fmt_h(rtf * 45.0 * 60.0)
    primock_520_h = fmt_h(rtf * 520.0 * 60.0)
    subset_90_h = fmt_h(rtf * 90.0 * 60.0)
    ceiling_min = 240.0 / rtf if rtf > 0 else float("inf")

    emit("Timing Probe — whisper-timestamped large-v3 on CPU")
    emit(f"Audio source: {audio_path}")
    emit(f"Audio duration transcribed: {target_sec/60:.1f} min")
    emit(f"Model load time: {load_s:.1f} s")
    emit(f"Transcription time: {tx_s:.1f} s")
    emit(f"Total wall-clock time: {total_s:.1f} s")
    emit(f"Real-time factor (RTF): {rtf:.2f}x  (transcription_time / 300s)")
    emit(f"Extrapolated — 45-min consultation: {consult_45_h:.2f} h")
    emit(f"Extrapolated — full PriMock57 (~520 min total): {primock_520_h:.2f} h")
    emit(f"Extrapolated — 10-consultation subset (~90 min): {subset_90_h:.2f} h")
    emit(f"Local ceiling (4h run window): {ceiling_min:.1f} min of audio")
    emit(
        f"README line: \"large-v3 CPU ≈ {rtf:.2f}× real-time; "
        f"local ceiling ≈ {ceiling_min:.1f} min audio per 4h window\""
    )

    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
