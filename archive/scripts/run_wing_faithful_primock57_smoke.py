"""Stage 3 — Wing-faithful tiny PriMock57 smoke test on the same 60 s slice.

What this does (intentionally minimal):
- Uses the SAME 60 s slice and SAME doctor-channel TextGrid reference as Stage 1
  (logs/primock57_smoke_test/torch28/...) so SHA-256 of audio + raw reference
  match Stage 1 exactly.
- Runs Whisper-medium via HuggingFace transformers.pipeline with Wing's
  configs.yaml settings: chunk_length_s=20, stride_length_s=5,
  language=english, task=transcribe.
- Applies WING'S OWN normalisation function `pre_process_transcript` from
  dataset_prepare/custom_dataset.py to BOTH the reference and the prediction,
  with the d_configs Wing ships in configs.yaml (remove_dysfluencies=True,
  nemo_text_normalisation.enabled=True/inverse=False, basictextnormalizer=True).
- Computes WER/CER with jiwer on the Wing-normalised pair.

Out of scope (documented as Stage 4 follow-up):
- SoX `mix_audio.sh` doctor+patient mixing (we use doctor channel only).
- scispaCy / UMLS for MC-WER (`nmslib-metabrainz` build fails on osx-arm64).
- `run_inference.py` end-to-end (it imports `dataset_prepare.custom_dataset`
  which top-level imports scispacy, hence the small stub below).
"""

from __future__ import annotations

import json
import os
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SMOKE_DIR = ROOT / "logs" / "primock57_smoke_test"
PRIMOCK = SMOKE_DIR / "primock57"
OUT = SMOKE_DIR / "wing_faithful"
OUT.mkdir(parents=True, exist_ok=True)

CONSULTATION = "day1_consultation01"
SLICE_SECONDS = 60.0
TARGET_SR = 16000
MODEL_ID = "openai/whisper-medium"
CONFIG_PATH = ROOT / "configs.yaml"

doctor_wav = PRIMOCK / "audio" / f"{CONSULTATION}_doctor.wav"
doctor_tg = PRIMOCK / "transcripts" / f"{CONSULTATION}_doctor.TextGrid"

trimmed_wav = OUT / f"{CONSULTATION}_doctor_first60s.wav"
ref_raw_path = OUT / f"{CONSULTATION}_doctor_first60s_reference.txt"
pred_raw_path = OUT / f"{CONSULTATION}_doctor_first60s_prediction.txt"
ref_wing_path = OUT / f"{CONSULTATION}_doctor_first60s_reference_wing.txt"
pred_wing_path = OUT / f"{CONSULTATION}_doctor_first60s_prediction_wing.txt"
manifest_path = OUT / "manifest.csv"
metrics_path = OUT / "metrics.json"
run_log_path = OUT / "04_run.log"


def stub_scispacy() -> None:
    """Stub `scispacy` and `scispacy.linking` for the Stage 3 smoke path.

    Wing's `dataset_prepare/custom_dataset.py` imports them at module top, but
    they are only consumed inside `Audio_Processor` / `get_medical_term_stats`,
    which we don't call. The PyPI install of `scispacy` fails on macOS arm64
    because of `nmslib-metabrainz`; this stub lets Wing's `pre_process_transcript`
    be imported faithfully without that build chain.
    """
    if "scispacy" not in sys.modules:
        sys.modules["scispacy"] = types.ModuleType("scispacy")
    if "scispacy.linking" not in sys.modules:
        linking = types.ModuleType("scispacy.linking")

        class EntityLinker:
            pass

        linking.EntityLinker = EntityLinker
        sys.modules["scispacy.linking"] = linking
    if "spacy" not in sys.modules:
        sys.modules["spacy"] = types.ModuleType("spacy")


log_lines: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    log_lines.append(msg)


def main() -> None:
    log("=" * 70)
    log("Stage 3 — Wing-faithful tiny PriMock57 smoke test")
    log("=" * 70)
    log(f"Python   : {sys.version.split()[0]}")
    log(f"Out dir  : {OUT}")
    log(f"Config   : {CONFIG_PATH}")

    stub_scispacy()
    log("Stubbed scispacy / scispacy.linking / spacy (smoke path does not use them)")

    sys.path.insert(0, str(ROOT))
    import dataset_prepare.custom_dataset as ds
    log(f"Imported dataset_prepare.custom_dataset from {ds.__file__}")
    log(f"  - itn        : {type(ds.itn).__module__}.{type(ds.itn).__name__}")
    log(f"  - tn         : {type(ds.tn).__module__}.{type(ds.tn).__name__}")
    log(f"  - normalizer : {type(ds.normalizer).__module__}.{type(ds.normalizer).__name__}")

    configs = ds.load_yaml(str(CONFIG_PATH))
    d_configs = configs["dataset"]
    log(f"d_configs: {json.dumps(d_configs, sort_keys=True)}")

    import librosa
    import numpy as np
    import pandas as pd
    import soundfile as sf
    import textgrid
    import torch
    from jiwer import cer, wer
    from transformers import pipeline

    log(f"torch={torch.__version__}, transformers loaded; device=CPU (forced)")

    audio, sr = librosa.load(str(doctor_wav), sr=TARGET_SR, mono=True)
    duration_full = len(audio) / sr
    n_samples = int(SLICE_SECONDS * sr)
    audio_trimmed = audio[:n_samples].astype(np.float32)
    duration_trimmed = len(audio_trimmed) / sr
    sf.write(str(trimmed_wav), audio_trimmed, sr)
    log(f"Trimmed: {trimmed_wav} ({duration_trimmed:.2f}s of {duration_full:.2f}s, sr={sr})")

    tg = textgrid.TextGrid.fromFile(str(doctor_tg))
    pieces = []
    for tier in tg.tiers:
        for interval in tier:
            if interval.maxTime <= 0 or interval.minTime >= SLICE_SECONDS:
                continue
            text = (interval.mark or "").strip()
            if text:
                pieces.append((float(interval.minTime), text))
    pieces.sort(key=lambda x: x[0])
    reference_raw = " ".join(p[1] for p in pieces).strip()
    ref_raw_path.write_text(reference_raw + "\n", encoding="utf-8")
    log(f"Reference (raw, TextGrid intervals): {len(reference_raw)} chars, {len(pieces)} intervals")

    log(f"Loading {MODEL_ID} on CPU, dtype=float32, chunk=20s/stride=5s ...")
    asr = pipeline(
        "automatic-speech-recognition",
        model=MODEL_ID,
        device=-1,
        dtype=torch.float32,
        chunk_length_s=configs["ASR"]["chunk_length_s"],
        stride_length_s=configs["ASR"]["stride_length_s"],
        generate_kwargs={"language": "english", "task": "transcribe"},
    )
    t0 = time.time()
    out = asr({"raw": audio_trimmed, "sampling_rate": sr})
    infer_time = time.time() - t0
    prediction_raw = out["text"].strip()
    pred_raw_path.write_text(prediction_raw + "\n", encoding="utf-8")
    log(f"Prediction (raw): {len(prediction_raw)} chars, inference {infer_time:.1f}s, RTF={infer_time/duration_trimmed:.3f}")

    log("Applying Wing pre_process_transcript to reference + prediction...")
    t0 = time.time()
    reference_wing = ds.pre_process_transcript(reference_raw, d_configs)
    pred_wing = ds.pre_process_transcript(prediction_raw, d_configs)
    norm_time = time.time() - t0
    ref_wing_path.write_text(reference_wing + "\n", encoding="utf-8")
    pred_wing_path.write_text(pred_wing + "\n", encoding="utf-8")
    log(f"Wing-normalised reference : {reference_wing!r}")
    log(f"Wing-normalised prediction: {pred_wing!r}")
    log(f"Wing normalisation took {norm_time:.2f}s for the pair")

    metrics = {
        "wer_raw": wer(reference_raw, prediction_raw),
        "cer_raw": cer(reference_raw, prediction_raw),
        "wer_wing": wer(reference_wing, pred_wing),
        "cer_wing": cer(reference_wing, pred_wing),
        "ref_word_count_raw": len(reference_raw.split()),
        "pred_word_count_raw": len(prediction_raw.split()),
        "ref_word_count_wing": len(reference_wing.split()),
        "pred_word_count_wing": len(pred_wing.split()),
    }

    pd.DataFrame(
        [
            {
                "audio": str(trimmed_wav),
                "label": reference_raw,
                "duration": duration_trimmed,
                "model": MODEL_ID,
                "prediction": prediction_raw,
                "norm_label": reference_wing,
                "norm_pred": pred_wing,
            }
        ]
    ).to_csv(manifest_path, index=False)
    log(f"Manifest: {manifest_path}")

    metrics_full = {
        "consultation": CONSULTATION,
        "channel": "doctor",
        "model": MODEL_ID,
        "slice_seconds": SLICE_SECONDS,
        "duration_trimmed_s": duration_trimmed,
        "inference_time_s": infer_time,
        "rtf": infer_time / duration_trimmed if duration_trimmed > 0 else None,
        "wing_normalisation_time_s": norm_time,
        "d_configs": d_configs,
        **metrics,
        "reference_raw": reference_raw,
        "reference_wing": reference_wing,
        "prediction_raw": prediction_raw,
        "prediction_wing": pred_wing,
    }
    metrics_path.write_text(json.dumps(metrics_full, indent=2), encoding="utf-8")
    log(f"Metrics: {metrics_path}")
    log(json.dumps({k: v for k, v in metrics.items()}, indent=2))


if __name__ == "__main__":
    try:
        main()
    finally:
        run_log_path.write_text("\n".join(log_lines), encoding="utf-8")
