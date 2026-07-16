"""
Stage 5 (B): Silero VAD filter-mode smoke test on the frozen 60 s PriMock57 wav.

Mirrors Wing's process_audio.AudioProcessor Silero path when:
  audio_processing.vad.enabled=True, method=Silero, mode=filter
without importing process_audio.py (which requires speechbrain at import time).

Uses torch.hub.load('snakers4/silero-vad', ...) and the same get_speech_timestamps /
collect_chunks / threshold logic as process_audio.py::_vad_silero_filter.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
SMOKE = ROOT / "logs" / "primock57_smoke_test"
BASE_WAV = SMOKE / "torch28" / "day1_consultation01_doctor_first60s.wav"
OUT_DIR = SMOKE / "stage5_silero_vad"
CONFIG_PATH = ROOT / "configs.yaml"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stub_scispacy() -> None:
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


def load_silero(vad_cfg: dict) -> tuple:
    hub_dir = torch.hub.get_dir()
    repo_dir = os.path.join(hub_dir, "snakers4_silero-vad_master")
    source = "local" if os.path.exists(repo_dir) else "github"
    repo = repo_dir if source == "local" else "snakers4/silero-vad"
    model, utils = torch.hub.load(
        repo_or_dir=repo,
        model="silero_vad",
        source=source,
        trust_repo=True,
    )
    return model, utils, vad_cfg


def vad_filter_waveform(
    y: torch.Tensor,
    model,
    utils,
    sr: int,
    vad_cfg: dict,
) -> tuple[torch.Tensor | None, list, str | None]:
    get_speech_timestamps, _, _, _, collect_chunks = utils
    timestamps = get_speech_timestamps(
        y,
        model,
        sampling_rate=sr,
        threshold=vad_cfg.get("threshold", 0.5),
    )
    if not timestamps:
        return None, [], "VAD (filter): no speech detected"
    speech = collect_chunks(timestamps, y)
    return speech, timestamps, None


def wing_norm_pair(ref_raw: str, pred_raw: str, d_configs: dict):
    stub_scispacy()
    sys.path.insert(0, str(ROOT))
    import dataset_prepare.custom_dataset as ds

    ref_w = ds.pre_process_transcript(ref_raw, d_configs)
    pred_w = ds.pre_process_transcript(pred_raw, d_configs)
    return ref_w, pred_w


def run_metrics(ref_wing: str, pred_wing: str) -> dict:
    from bert_score import score as bert_score_fn
    from jiwer import cer, wer
    from sentence_transformers import SentenceTransformer
    import torch.nn.functional as F

    out: dict = {}
    out["wer_wing"] = float(wer(ref_wing, pred_wing))
    out["cer_wing"] = float(cer(ref_wing, pred_wing))

    device = "cpu"
    st = SentenceTransformer("all-roberta-large-v1", device=device)
    embs = st.encode([ref_wing, pred_wing], convert_to_tensor=True, show_progress_bar=False)
    embs = F.normalize(embs, p=2, dim=1)
    sim = float((embs[0] * embs[1]).sum().item())
    out["semantic_cosine"] = sim

    def safe(s: str) -> str:
        return s if s.strip() else "."

    P, R, F1 = bert_score_fn(
        [safe(pred_wing)],
        [safe(ref_wing)],
        lang="en",
        rescale_with_baseline=True,
    )
    out["bertscore_precision"] = float(P[0])
    out["bertscore_recall"] = float(R[0])
    out["bertscore_f1"] = float(F1[0])
    return out


def whisper_predict(wav_path: Path, asr_cfg: dict) -> str:
    from transformers import pipeline

    dtype = torch.float32
    audio, sr = librosa.load(str(wav_path), sr=16000, mono=True)
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-medium",
        device=-1,
        dtype=dtype,
        chunk_length_s=asr_cfg["chunk_length_s"],
        stride_length_s=asr_cfg["stride_length_s"],
        generate_kwargs={"language": "english", "task": "transcribe"},
    )
    t0 = time.time()
    out = asr({"raw": audio.astype(np.float32), "sampling_rate": sr})
    elapsed = time.time() - t0
    text = out["text"].strip()
    return text, elapsed, len(audio) / sr


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH) as f:
        configs = yaml.safe_load(f)
    vad_cfg = configs["audio_processing"]["vad"]
    asr_cfg = configs["ASR"]
    d_configs = configs["dataset"]

    if not vad_cfg.get("enabled") or vad_cfg.get("method") != "Silero":
        raise SystemExit("configs.yaml: expected vad.enabled=True and method=Silero")

    ref_raw = (SMOKE / "torch28" / "day1_consultation01_doctor_first60s_reference.txt").read_text(
        encoding="utf-8"
    ).rstrip("\n")

    # --- Baseline (no VAD re-encode): use frozen wav as-is ---
    base_sha = sha256_file(BASE_WAV)
    base_dur = librosa.get_duration(path=str(BASE_WAV), sr=16000)
    y_np, sr = librosa.load(str(BASE_WAV), sr=16000, mono=True)
    base_dur_librosa = len(y_np) / sr

    print("Loading Silero VAD (torch.hub)...", flush=True)
    t0 = time.time()
    model, utils, _ = load_silero(vad_cfg)
    print(f"  loaded in {time.time() - t0:.1f}s", flush=True)

    y = torch.from_numpy(y_np.astype(np.float32))
    if vad_cfg.get("mode", "filter") != "filter":
        raise SystemExit("This smoke script only implements mode=filter")

    filtered, timestamps, vad_note = vad_filter_waveform(y, model, utils, sr, vad_cfg)
    n_segments = len(timestamps)
    if filtered is None:
        filtered_wav_path = OUT_DIR / "day1_consultation01_doctor_first60s_vad_filtered.wav"
        sf.write(str(filtered_wav_path), y_np, sr)
        filtered_dur = base_dur_librosa
        vad_warning = vad_note or "using original audio"
        used_original = True
    else:
        filtered_np = filtered.numpy().astype(np.float32)
        filtered_dur = len(filtered_np) / sr
        filtered_wav_path = OUT_DIR / "day1_consultation01_doctor_first60s_vad_filtered.wav"
        sf.write(str(filtered_wav_path), filtered_np, sr)
        vad_warning = ""
        used_original = False

    meta = {
        "config_source": str(CONFIG_PATH),
        "vad": vad_cfg,
        "baseline": {
            "path": str(BASE_WAV),
            "sha256": base_sha,
            "duration_s": round(base_dur_librosa, 6),
            "librosa_duration_s": round(base_dur, 6),
        },
        "vad_filtered": {
            "path": str(filtered_wav_path),
            "sha256": sha256_file(filtered_wav_path),
            "duration_s": round(filtered_dur, 6),
            "n_speech_segments": n_segments,
            "used_original_audio_fallback": used_original,
            "vad_warning": vad_warning,
        },
        "duration_delta_s": round(filtered_dur - base_dur_librosa, 6),
        "implementation_note": (
            "Silero load + filter mirrors process_audio.AudioProcessor._init_models "
            "and _vad_silero_filter; denoise path not imported (speechbrain not required)."
        ),
    }
    (OUT_DIR / "vad_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rows = []
    for label, wav_path in [("baseline_audio", BASE_WAV), ("silero_vad_filter", filtered_wav_path)]:
        pred_raw, infer_s, audio_len = whisper_predict(wav_path, asr_cfg)
        ref_w, pred_w = wing_norm_pair(ref_raw, pred_raw, d_configs)
        m = run_metrics(ref_w, pred_w)
        pred_sha = hashlib.sha256(pred_raw.encode()).hexdigest()
        rows.append(
            {
                "condition": label,
                "audio_sha256": sha256_file(wav_path),
                "duration_s": round(audio_len, 6),
                "inference_time_s": round(infer_s, 6),
                "prediction_sha256": pred_sha,
                "WER_Wing": m["wer_wing"],
                "CER_Wing": m["cer_wing"],
                "semantic_cosine": m["semantic_cosine"],
                "BERTScore_precision": m["bertscore_precision"],
                "BERTScore_recall": m["bertscore_recall"],
                "BERTScore_F1": m["bertscore_f1"],
                "notes": (
                    "frozen torch28 slice; Whisper-medium chunk inference"
                    if label == "baseline_audio"
                    else (
                        "VAD filter output"
                        + ("; fallback to original (no speech timestamps)" if used_original else "")
                    )
                ),
            }
        )

    csv_path = OUT_DIR / "vad_single_sample_comparison.csv"
    fields = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "# Silero VAD single-sample comparison (60 s PriMock57 doctor)",
        "",
        f"Baseline wav: `{BASE_WAV.relative_to(ROOT)}`",
        f"VAD wav: `{filtered_wav_path.relative_to(ROOT)}`",
        "",
        "| " + " | ".join(fields) + " |",
        "|" + "|".join(["---"] * len(fields)) + "|",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(r[k]) for k in fields) + " |")
    md_lines.append("")
    (OUT_DIR / "vad_single_sample_comparison.md").write_text("\n".join(md_lines), encoding="utf-8")

    (OUT_DIR / "04_run.log").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print("Wrote:", OUT_DIR / "vad_metadata.json")
    print("Wrote:", csv_path)
    print("Wrote:", OUT_DIR / "vad_single_sample_comparison.md")


if __name__ == "__main__":
    main()
