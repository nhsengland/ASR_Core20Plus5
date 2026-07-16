"""Stage 3 vs Stage 1 torch28 comparison for the same 60 s PriMock57 slice."""

from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WING = ROOT
S1 = ROOT.parent / "torch28"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def main() -> None:
    s1_metrics = json.loads((S1 / "metrics.json").read_text())
    s3_metrics = json.loads((WING / "metrics.json").read_text())

    print("=" * 78)
    print("Stage 3 (Wing-faithful) vs Stage 1 torch28 — same 60 s PriMock57 slice")
    print("=" * 78)
    print(f"Audio    : {s3_metrics['consultation']} (channel={s3_metrics['channel']})")
    print(f"Slice    : {s3_metrics['slice_seconds']:.0f} s")
    print(f"Model    : {s3_metrics['model']}")
    print()

    print("Same-input SHA-256 confirmation")
    print("-" * 78)
    files = [
        ("day1_consultation01_doctor_first60s.wav", "trimmed audio"),
        ("day1_consultation01_doctor_first60s_reference.txt", "raw reference"),
        ("day1_consultation01_doctor_first60s_prediction.txt", "raw prediction"),
    ]
    for fname, label in files:
        ha = sha256(S1 / fname)
        hb = sha256(WING / fname)
        same = "IDENTICAL" if ha == hb else "DIFFERENT"
        print(f"  {label:<24} ({fname[:50]:<50}) : {same}")
        if ha != hb:
            print(f"    Stage1 torch28 : {ha}")
            print(f"    Stage3 wing    : {hb}")
    print()

    print("Metric comparison (raw + normalised)")
    print("-" * 78)
    rows = [
        ("WER (raw)",
         s1_metrics.get("wer_raw"),
         s3_metrics.get("wer_raw")),
        ("CER (raw)",
         s1_metrics.get("cer_raw"),
         s3_metrics.get("cer_raw")),
        ("Reference word count (raw)",
         s1_metrics.get("ref_word_count_raw"),
         s3_metrics.get("ref_word_count_raw")),
        ("Prediction word count (raw)",
         s1_metrics.get("pred_word_count_raw"),
         s3_metrics.get("pred_word_count_raw")),
    ]
    print(f"  {'metric':<35} {'Stage 1 torch28':>18} {'Stage 3 wing':>18}   delta")
    for label, a, b in rows:
        delta = (a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else "n/a"
        print(f"  {label:<35} {a:>18} {b:>18}   {delta}")
    print()

    print("Normalised metrics — different normalisers, NOT directly comparable")
    print("-" * 78)
    print(f"  Stage 1 torch28 normaliser : whisper_normalizer.EnglishTextNormalizer")
    print(f"  Stage 3 wing    normaliser : Wing pre_process_transcript")
    print(f"      = remove_dysfluencies(True) + nemo TN(forward) + basictextnormalizer(True)")
    print()
    print(f"  WER (Stage 1, EnglishTextNormalizer) : {s1_metrics['wer_normalised']:.6f}")
    print(f"  CER (Stage 1, EnglishTextNormalizer) : {s1_metrics['cer_normalised']:.6f}")
    print(f"  WER (Stage 3, Wing pipeline)         : {s3_metrics['wer_wing']:.6f}")
    print(f"  CER (Stage 3, Wing pipeline)         : {s3_metrics['cer_wing']:.6f}")
    print()
    print(f"  Reference word count (Stage 1, EnglishTextNormalizer) : {s1_metrics['ref_word_count_normalised']}")
    print(f"  Reference word count (Stage 3, Wing pipeline)         : {s3_metrics['ref_word_count_wing']}")
    print(f"  Prediction word count (Stage 1, EnglishTextNormalizer): {s1_metrics['pred_word_count_normalised']}")
    print(f"  Prediction word count (Stage 3, Wing pipeline)        : {s3_metrics['pred_word_count_wing']}")
    print()

    print("Reference normalisation diff (Stage 1 EnglishNormalizer -> Stage 3 Wing)")
    print("-" * 78)
    s1_ref_norm = s1_metrics["reference_normalised"]
    s3_ref_norm = s3_metrics["reference_wing"]
    diff = list(
        difflib.unified_diff(
            (s1_ref_norm + "\n").splitlines(keepends=True),
            (s3_ref_norm + "\n").splitlines(keepends=True),
            fromfile="stage1.reference_normalised",
            tofile="stage3.reference_wing",
            n=1,
        )
    )
    print("(no diff)" if not diff else "".join(diff))
    print()

    print("Prediction normalisation diff (Stage 1 EnglishNormalizer -> Stage 3 Wing)")
    print("-" * 78)
    s1_pred_norm = s1_metrics["prediction_normalised"]
    s3_pred_norm = s3_metrics["prediction_wing"]
    diff = list(
        difflib.unified_diff(
            (s1_pred_norm + "\n").splitlines(keepends=True),
            (s3_pred_norm + "\n").splitlines(keepends=True),
            fromfile="stage1.prediction_normalised",
            tofile="stage3.prediction_wing",
            n=1,
        )
    )
    print("(no diff)" if not diff else "".join(diff))
    print()

    print("Interpretation")
    print("-" * 78)
    print("  - Audio + raw reference + raw prediction are byte-identical between")
    print("    Stage 1 torch28 and Stage 3 wing_faithful. The inference path is")
    print("    therefore unchanged and any metric difference comes entirely from")
    print("    the normalisation step (numerator/denominator change in WER/CER),")
    print("    NOT from a change in pipeline or model behaviour.")
    print(f"  - Stage 1 normaliser  -> ref_words={s1_metrics['ref_word_count_normalised']}, "
          f"pred_words={s1_metrics['pred_word_count_normalised']}, "
          f"WER={s1_metrics['wer_normalised']:.4f}, CER={s1_metrics['cer_normalised']:.4f}")
    print(f"  - Stage 3 Wing path   -> ref_words={s3_metrics['ref_word_count_wing']}, "
          f"pred_words={s3_metrics['pred_word_count_wing']}, "
          f"WER={s3_metrics['wer_wing']:.4f}, CER={s3_metrics['cer_wing']:.4f}")


if __name__ == "__main__":
    main()
