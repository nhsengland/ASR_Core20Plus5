#!/usr/bin/env python3
"""
Sanity-check that word confidence is correctly tied to Whisper subtokens.

Two modes:

  csv   (default, offline) — sample rows from word_confidence.csv and check
        conf_mean ≈ lib_confidence (library geometric mean of the same
        token_logprobs the monkey-patch captured). Large gaps mean the patch
        and the library saw different tensors, or Wing-norm split a word and
        duplicated confidence onto child tokens.

  live  — re-transcribe one short wav with the monkey-patch, print per-word
        token_logprobs, and verify:
            conf_mean == round(exp(mean(token_logprobs)), 6)
            conf_mean ≈ lib_confidence (within 1e-3; library rounds to 3 dp)

Usage:
  python scripts/audit_word_confidence.py --mode csv \\
      --run-dir results/mc_fixes/smoke4_doctor/<ts> --n 25 --seed 42

  python scripts/audit_word_confidence.py --mode live \\
      --audio logs/primock57_smoke_test/primock57/audio/day1_consultation01_doctor.wav \\
      --max-sec 30 --device cpu
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_csv_skip_comments(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = [line for line in f if not line.startswith("#")]
    return list(csv.DictReader(rows))


def audit_csv(run_dir: Path, n: int, seed: int) -> int:
    paths = sorted(run_dir.glob("**/word_confidence.csv"))
    if not paths:
        raise SystemExit(f"no word_confidence.csv under {run_dir}")

    rows: list[tuple[str, dict]] = []
    for p in paths:
        for r in read_csv_skip_comments(p):
            rows.append((p.parent.name, r))

    rng = random.Random(seed)
    sample = rows if len(rows) <= n else rng.sample(rows, n)

    print(f"=== word-confidence CSV audit (n={len(sample)} of {len(rows)}) ===")
    print(f"run_dir: {run_dir}")
    print()
    print(
        f"{'cid':<28} {'word':<18} {'n_sub':>5} {'conf_mean':>10} "
        f"{'lib_conf':>10} {'|Δ|':>8}  note"
    )

    n_ok = n_miss = n_gap = n_shared = 0
    for cid, r in sample:
        word = (r.get("word") or r.get("norm") or "")[:16]
        cm = r.get("conf_mean", "")
        lc = r.get("lib_confidence", "")
        ns = r.get("n_subtokens", "")
        note = ""
        if cm in ("", None) or lc in ("", None):
            n_miss += 1
            note = "MISSING conf"
        else:
            try:
                d = abs(float(cm) - float(lc))
            except ValueError:
                n_miss += 1
                note = "non-numeric"
                d = float("nan")
            else:
                # Library rounds to 3 dp; our conf_mean to 6 dp.
                if d <= 0.0015:
                    n_ok += 1
                    note = "ok"
                else:
                    n_gap += 1
                    note = "GAP>1.5e-3"
                # Heuristic: Wing-norm can split one Whisper word into several
                # hyp rows that share the same confidence (duplicated arms).
                if ns in ("0", "1", "") and d <= 0.0015:
                    pass
        print(
            f"{cid:<28} {word:<18} {ns:>5} {cm:>10} {lc:>10} "
            f"{(abs(float(cm)-float(lc)) if cm and lc else float('nan')):>8.4f}  {note}"
        )

    print()
    print(f"ok (Δ≤0.0015): {n_ok}   gaps: {n_gap}   missing: {n_miss}")
    print(
        "Interpretation: ok ≈ monkey-patch captured the same word_logprobs "
        "the library used for `confidence`. Gaps need live mode."
    )
    return 0 if n_gap == 0 and n_miss == 0 else 1


def audit_live(audio: Path, max_sec: float, device: str) -> int:
    import numpy as np
    import soundfile as sf

    import tier1_analysis as t1

    diag = t1.install_logprob_capture()
    import whisper_timestamped as whisper_ts

    audio_np, sr = sf.read(str(audio), dtype="float32", always_2d=False)
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1).astype(np.float32)
    if sr != 16000:
        raise SystemExit(f"expected 16 kHz, got {sr}")
    if max_sec and max_sec > 0:
        audio_np = audio_np[: int(max_sec * sr)]

    print(f"[live] loading large-v3 on {device} ...")
    model = whisper_ts.load_model("large-v3", device=device, download_root=str(ROOT / ".whisper_cache"))
    result = whisper_ts.transcribe(
        model,
        audio_np,
        language="en",
        verbose=False,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        logprob_threshold=-1.0,
        temperature=0,
    )

    print(f"[live] patch calls={diag['calls']} captured={diag['captured']}")
    print()
    print(
        f"{'word':<20} {'n':>3} {'conf_mean':>10} {'lib':>8} {'recompute':>10} {'match':>6}  logprobs"
    )
    n_ok = n_fail = n_nocap = 0
    for seg in result.get("segments", []):
        for w in seg.get("words", []) or []:
            tlp = w.get("token_logprobs")
            lib = w.get("confidence")
            text = (w.get("text") or "")[:18]
            if not tlp:
                n_nocap += 1
                print(f"{text:<20} {'—':>3} {'—':>10} {lib!s:>8} {'—':>10} {'NOCAP':>6}")
                continue
            cm, _, _ = t1.conf_arms(tlp)
            recompute = round(math.exp(sum(tlp) / len(tlp)), 6)
            match = abs((cm or 0) - recompute) < 1e-9 and (
                lib is None or abs((cm or 0) - float(lib)) <= 0.0015
            )
            if match:
                n_ok += 1
            else:
                n_fail += 1
            lp_preview = "[" + ", ".join(f"{v:.3f}" for v in tlp[:6])
            if len(tlp) > 6:
                lp_preview += ", …"
            lp_preview += "]"
            print(
                f"{text:<20} {len(tlp):>3} {cm!s:>10} {lib!s:>8} {recompute:>10.6f} "
                f"{'OK' if match else 'FAIL':>6}  {lp_preview}"
            )

    print()
    print(f"ok={n_ok}  fail={n_fail}  no_capture={n_nocap}")
    print(
        "Trust rule: if captured≈calls and fail=0, the monkey-patch is wiring "
        "the correct subtoken logprobs into conf_mean for each Whisper word."
    )
    return 0 if n_fail == 0 and n_nocap == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("csv", "live"), default="csv")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--audio", type=Path)
    ap.add_argument("--max-sec", type=float, default=30.0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.mode == "csv":
        if not args.run_dir:
            raise SystemExit("--run-dir required for csv mode")
        return audit_csv(args.run_dir, args.n, args.seed)
    if not args.audio:
        raise SystemExit("--audio required for live mode")
    return audit_live(args.audio, args.max_sec, args.device)


if __name__ == "__main__":
    raise SystemExit(main())
