#!/usr/bin/env python3
"""
Recompute MC-WER on WORD-LEVEL medical tokens from existing mc_join_table.csv files,
for comparison with the term-level (underscore-joined) MC-WER in wer_summary.csv.

Why: run_q1_pipeline.compute_wer_summary builds the reference MC sequence as one
underscore-joined ENTITY term per medical reference WORD (e.g. the two words of
"blood pressure" each contribute the token "blood_pressure"), while the hypothesis
side contributes one plain WORD token each ("blood", "pressure"). jiwer can then
never match multi-word concepts even when the ASR output is perfect, so every
word of every multi-word concept is scored as a substitution.

Word-level definition used here (population identical to the join table / AUROC):
  N    = number of medical reference words (join rows)
  dels = rows with empty hypothesis_word (no aligned hyp word)
  subs = rows with a hyp word where is_correct == false
  word-level MC-WER = (subs + dels) / N        (insertions not observable here;
                                                they were <=1 in both channels)

Usage (on the machine that has the run outputs, e.g. AWS):
  python scripts/mc_wer_wordlevel.py --run-dir results/q1/full_doctor_.../<timestamp>
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_csv_skip_comments(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = [line for line in f if not line.startswith("#")]
    return list(csv.DictReader(rows))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    args = ap.parse_args()

    join_paths = sorted(args.run_dir.glob("**/mc_join_table.csv"))
    if not join_paths:
        raise SystemExit(f"no mc_join_table.csv under {args.run_dir}")

    tot_n = tot_subs = tot_dels = tot_correct = 0
    per_consultation: list[tuple[str, int, int, int, float]] = []

    for p in join_paths:
        rows = read_csv_skip_comments(p)
        if not rows:
            continue
        cid = rows[0].get("consultation_id", p.parent.name)
        n = len(rows)
        dels = sum(1 for r in rows if not (r.get("hypothesis_word") or "").strip())
        subs = sum(
            1
            for r in rows
            if (r.get("hypothesis_word") or "").strip()
            and str(r.get("is_correct", "")).strip().lower() != "true"
        )
        correct = n - dels - subs
        wer = (subs + dels) / n if n else 0.0
        per_consultation.append((cid, n, subs, dels, wer))
        tot_n += n
        tot_subs += subs
        tot_dels += dels
        tot_correct += correct

    print(f"run_dir              : {args.run_dir}")
    print(f"consultations        : {len(per_consultation)}")
    print(f"medical ref words (N): {tot_n}")
    print(f"word-level subs      : {tot_subs}")
    print(f"word-level dels      : {tot_dels}")
    print(f"word-level correct   : {tot_correct}")
    pooled = (tot_subs + tot_dels) / tot_n if tot_n else 0.0
    macro = (
        sum(w for *_, w in per_consultation) / len(per_consultation)
        if per_consultation
        else 0.0
    )
    print(f"pooled word-level MC-WER : {pooled:.4f}  (= (S+D)/N)")
    print(f"macro word-level MC-WER  : {macro:.4f}")
    print()
    print("Compare against wer_summary.csv mc_wer (term-level, inflated) per consultation:")
    for cid, n, subs, dels, wer in per_consultation[:5]:
        print(f"  {cid:<28s} N={n:<5d} S={subs:<4d} D={dels:<3d} word-level={wer:.4f}")
    if len(per_consultation) > 5:
        print(f"  ... ({len(per_consultation) - 5} more)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
