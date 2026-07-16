"""Compare torch 2.6 vs torch 2.8 smoke-test artifacts (Whisper-medium, day1_consultation01)."""

import difflib
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
A = ROOT / "torch26"
B = ROOT / "torch28"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def main() -> None:
    metrics_a = json.loads((A / "metrics.json").read_text())
    metrics_b = json.loads((B / "metrics.json").read_text())

    print("=" * 70)
    print("Smoke-test comparison: torch 2.6 vs torch 2.8")
    print("=" * 70)
    print(f"Audio:        {metrics_a['consultation']} (channel={metrics_a['channel']})")
    print(f"Slice:        {metrics_a['slice_seconds']:.0f}s")
    print(f"Model:        {metrics_a['model']}")
    print()

    keys = [
        "wer_raw",
        "wer_normalised",
        "cer_raw",
        "cer_normalised",
        "rtf",
        "inference_time_s",
        "ref_word_count_raw",
        "pred_word_count_raw",
    ]
    print(f"{'metric':<25} {'torch 2.6':>14} {'torch 2.8':>14} {'delta':>14}")
    print("-" * 70)
    for k in keys:
        a, b = metrics_a[k], metrics_b[k]
        delta = (a - b) if isinstance(a, (int, float)) else 0
        print(f"{k:<25} {a:>14.6f} {b:>14.6f} {delta:>14.6f}")
    print()

    print("File-level SHA-256 comparison")
    print("-" * 70)
    files = [
        "day1_consultation01_doctor_first60s.wav",
        "day1_consultation01_doctor_first60s_reference.txt",
        "day1_consultation01_doctor_first60s_prediction.txt",
    ]
    for fname in files:
        ha = sha256(A / fname)
        hb = sha256(B / fname)
        same = "IDENTICAL" if ha == hb else "DIFFERENT"
        print(f"{fname:<55} {same}")
        if ha != hb:
            print(f"  torch26: {ha}")
            print(f"  torch28: {hb}")
    print()

    print("Reference transcript diff (torch26 -> torch28)")
    print("-" * 70)
    ref_a = read_text(A / "day1_consultation01_doctor_first60s_reference.txt")
    ref_b = read_text(B / "day1_consultation01_doctor_first60s_reference.txt")
    ref_diff = list(
        difflib.unified_diff(
            ref_a.splitlines(keepends=True),
            ref_b.splitlines(keepends=True),
            fromfile="torch26/reference.txt",
            tofile="torch28/reference.txt",
            n=1,
        )
    )
    if not ref_diff:
        print("(no diff)")
    else:
        print("".join(ref_diff))
    print()

    print("Prediction transcript diff (torch26 -> torch28)")
    print("-" * 70)
    pred_a = read_text(A / "day1_consultation01_doctor_first60s_prediction.txt")
    pred_b = read_text(B / "day1_consultation01_doctor_first60s_prediction.txt")
    pred_diff = list(
        difflib.unified_diff(
            pred_a.splitlines(keepends=True),
            pred_b.splitlines(keepends=True),
            fromfile="torch26/prediction.txt",
            tofile="torch28/prediction.txt",
            n=1,
        )
    )
    if not pred_diff:
        print("(no diff)")
    else:
        print("".join(pred_diff))


if __name__ == "__main__":
    main()
