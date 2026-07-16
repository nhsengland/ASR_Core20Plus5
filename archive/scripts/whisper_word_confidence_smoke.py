"""
Whisper-timestamped word-confidence smoke test on the frozen 60 s PriMock57 wav.

Runs linto-ai/whisper-timestamped (model=tiny, CPU, language=en, library defaults
otherwise: greedy decoding, compute_word_confidence=True,
include_punctuation_in_confidence=False) on the same 60 s clip already used by
the other smoke tests, then writes a 3-layer working log:

  Layer a (raw):       logs/primock57_smoke_test/whisper_word_confidence/raw_output.json
  Layer b (worked ex): printed to stdout (captured in run.log), used to hand-author
                       worked_example.md from real numbers.
  Layer c (per-word):  logs/primock57_smoke_test/whisper_word_confidence/word_confidence.csv

Library confidence formula (transcribe.py master, lines 989 / 1296 / 1796, see plan):
    word_confidence = round( exp( mean(per-token logprobs for the word's
                              sub-tokens, after stripping trailing punctuation
                              when include_punctuation_in_confidence=False) ),
                             3 )
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SMOKE = ROOT / "logs" / "primock57_smoke_test"
DEFAULT_AUDIO = SMOKE / "torch28" / "day1_consultation01_doctor_first60s.wav"
DEFAULT_OUT_DIR = SMOKE / "whisper_word_confidence"
MODEL_CACHE = ROOT / ".whisper_cache"

MODEL_NAME = "tiny"
DEVICE = "cpu"
LANGUAGE = "en"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def display_path(p: Path) -> str:
    """Render path relative to ROOT when possible; tolerate relative inputs."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio", type=Path, default=DEFAULT_AUDIO,
        help="path to a 16 kHz mono wav (default: the MVP1 60 s smoke clip)",
    )
    parser.add_argument(
        "--out_dir", type=Path, default=DEFAULT_OUT_DIR,
        help="output directory for raw_output.json / word_confidence.csv",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audio_path: Path = args.audio
    out_dir: Path = args.out_dir
    raw_json = out_dir / "raw_output.json"
    per_word_csv = out_dir / "word_confidence.csv"

    if not audio_path.exists():
        print(f"[FATAL] audio missing: {audio_path}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    MODEL_CACHE.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import soundfile as sf
    import torch
    import whisper
    import whisper_timestamped

    print("=== env ===")
    print(f"python                : {sys.version.split()[0]}")
    print(f"torch                 : {torch.__version__}")
    print(f"openai-whisper        : {getattr(whisper, '__version__', 'unknown')}")
    print(f"whisper-timestamped   : {getattr(whisper_timestamped, '__version__', 'unknown')}")
    print(f"device                : {DEVICE}")
    print(f"model                 : {MODEL_NAME}")
    print(f"language              : {LANGUAGE}")
    print(f"audio                 : {audio_path}")
    print(f"audio sha256          : {sha256_file(audio_path)}")
    print(f"out_dir               : {out_dir}")
    print()

    print("=== load model ===")
    print(f"download_root         : {MODEL_CACHE}")
    t0 = time.perf_counter()
    model = whisper_timestamped.load_model(
        MODEL_NAME, device=DEVICE, download_root=str(MODEL_CACHE)
    )
    print(f"loaded in {time.perf_counter() - t0:.2f}s  is_multilingual={model.is_multilingual}")

    print()
    print("=== load audio (soundfile, bypass ffmpeg) ===")
    audio_np, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1).astype(np.float32)
    print(f"sample rate           : {sr}")
    print(f"shape                 : {audio_np.shape}  dtype={audio_np.dtype}")
    if sr != 16000:
        raise RuntimeError(f"expected 16 kHz audio, got {sr}")

    print()
    print("=== transcribe ===")
    t0 = time.perf_counter()
    result = whisper_timestamped.transcribe(
        model,
        audio_np,
        language=LANGUAGE,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0
    print(f"transcribe took {elapsed:.2f}s  segments={len(result.get('segments', []))}")

    raw_json.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {display_path(raw_json)}  ({raw_json.stat().st_size} bytes)")

    from whisper.tokenizer import get_tokenizer

    try:
        tokenizer = get_tokenizer(
            multilingual=model.is_multilingual,
            num_languages=getattr(model, "num_languages", 99),
            task="transcribe",
            language=LANGUAGE,
        )
    except TypeError:
        tokenizer = get_tokenizer(
            multilingual=model.is_multilingual,
            task="transcribe",
            language=LANGUAGE,
        )

    def encode_word_with_space(text: str) -> list[int]:
        return tokenizer.encode(" " + text)

    print()
    print("=== layer c: per-word csv ===")
    rows: list[dict] = []
    for seg_idx, seg in enumerate(result.get("segments", [])):
        for word in seg.get("words", []):
            text = word.get("text", "")
            n_sub = len(encode_word_with_space(text)) if text else 0
            rows.append(
                {
                    "word": text,
                    "start": word.get("start"),
                    "end": word.get("end"),
                    "confidence": word.get("confidence"),
                    "segment_id": seg.get("id", seg_idx),
                    "n_subtokens": n_sub,
                }
            )

    with per_word_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["word", "start", "end", "confidence", "segment_id", "n_subtokens"],
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {display_path(per_word_csv)}  rows={len(rows)}")

    print()
    print("=== layer b: worked example ===")

    import string

    _trailing_punc = set(string.punctuation) - {"-", "'"}

    def has_trailing_punctuation(text: str) -> bool:
        return bool(text) and text[-1] in _trailing_punc

    chosen: dict | None = None
    fallback: dict | None = None
    for seg_idx, seg in enumerate(result.get("segments", [])):
        for w_idx, word in enumerate(seg.get("words", [])):
            text = word.get("text", "")
            if not text:
                continue
            subtokens = encode_word_with_space(text)
            payload = {
                "seg_idx": seg_idx,
                "w_idx": w_idx,
                "segment": seg,
                "word": word,
                "subtokens": subtokens,
            }
            if len(subtokens) >= 2 and not has_trailing_punctuation(text):
                chosen = payload
                break
            if len(subtokens) >= 2 and fallback is None:
                fallback = payload
        if chosen is not None:
            break
    if chosen is None:
        chosen = fallback

    if chosen is None:
        print("[WARN] no multi-token word found; layer b worked-example skipped")
    else:
        seg = chosen["segment"]
        word = chosen["word"]
        subtokens = chosen["subtokens"]
        decoded_pieces = [tokenizer.decode([t]) for t in subtokens]

        c_word = float(word["confidence"])
        c_seg = float(seg["confidence"])
        avg_lp = float(seg["avg_logprob"])
        ln_c_word = math.log(c_word) if c_word > 0 else float("-inf")
        ln_c_seg = math.log(c_seg) if c_seg > 0 else float("-inf")
        delta = ln_c_seg - avg_lp

        seg_content_tokens = [
            t for t in seg.get("tokens", []) if t < tokenizer.timestamp_begin
        ]
        seg_pieces = [tokenizer.decode([t]) for t in seg_content_tokens]

        print(f"chosen segment idx                : {chosen['seg_idx']}")
        print(f"segment text                      : {seg.get('text')!r}")
        print(f"segment tokens (content only ids) : {seg_content_tokens}")
        print(f"segment tokens (decoded pieces)   : {seg_pieces}")
        print(f"segment avg_logprob               : {avg_lp:.6f}")
        print(f"segment confidence (c_seg)        : {c_seg:.3f}")
        print(f"ln(c_seg)                         : {ln_c_seg:.6f}")
        print(f"ln(c_seg) - avg_logprob           : {delta:+.6f}   "
              "(c_seg excludes punctuation+timestamps; avg_logprob includes all)")
        print()
        print(f"chosen word idx in segment        : {chosen['w_idx']}")
        print(f"word text                         : {word.get('text')!r}")
        print(f"word start, end                   : {word.get('start')}, {word.get('end')}")
        print(f"word confidence (c_word)          : {c_word:.3f}")
        print(f"ln(c_word) (= mean per-tok logp)  : {ln_c_word:.6f}")
        print(f"sub-token ids (encode(' '+word))  : {subtokens}")
        print(f"sub-token decoded pieces          : {decoded_pieces}")
        print(f"n_subtokens                       : {len(subtokens)}")

    print()
    print("=== done ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
