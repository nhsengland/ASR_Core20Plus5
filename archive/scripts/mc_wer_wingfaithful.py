#!/usr/bin/env python3
"""
Wing-faithful MC-WER over an existing Q1 run directory (read-only).

Reproduces the OG repo's Table-6 semantics exactly, using the OG functions:
  1. scispaCy en_core_sci_lg + UMLS linker entity extraction on BOTH sides
     (reference AND hypothesis) via dataset_prepare.custom_dataset.
     get_medical_term_stats — one comma-joined term list per consultation.
  2. calculate_metrics.calc_mc_wer — transform_units underscore-joins
     multi-word terms symmetrically on both sides, then jiwer.wer.

This differs from run_q1_pipeline.compute_wer_summary, which extracts entities
on the reference only and uses aligned single hypothesis words on the other
side (asymmetric -> multi-word concepts can never match -> inflated MC-WER).

Inputs: per-consultation transcript_reference_normalised.txt and
transcript_hypothesis_normalised.txt written by run_q1_pipeline.py.
Both are already Wing-normalised lowercase/punctuation-free text, matching
what Wing's prepare_primock57 feeds into get_medical_term_stats.

Run on the machine with scispaCy + UMLS installed (AWS):
  python scripts/mc_wer_wingfaithful.py --run-dir results/q1/<run>/<timestamp>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_transcript_body(path: Path) -> str:
    lines = [
        ln for ln in path.read_text(encoding="utf-8").splitlines()
        if not ln.startswith("#")
    ]
    return " ".join(" ".join(lines).split())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Where to write results (default: <run-dir>/mc_wer_wingfaithful.json)",
    )
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    run_dir: Path = args.run_dir
    if not run_dir.is_dir():
        raise SystemExit(f"run dir does not exist: {run_dir}")

    rows = []
    for ref_txt in sorted(run_dir.glob("**/transcript_reference_normalised.txt")):
        d = ref_txt.parent
        hyp_txt = d / "transcript_hypothesis_normalised.txt"
        if not hyp_txt.exists():
            print(f"[skip] {d.name}: missing hypothesis transcript")
            continue
        rows.append(
            {
                "consultation_id": d.name,
                "label": read_transcript_body(ref_txt),
                "norm_pred": read_transcript_body(hyp_txt),
            }
        )
    if not rows:
        raise SystemExit(f"no transcript pairs found under {run_dir}")
    print(f"[wingfaithful] consultations: {len(rows)}")

    import pandas as pd
    import spacy
    from scispacy.linking import EntityLinker  # noqa: F401

    from dataset_prepare.custom_dataset import get_medical_term_stats
    from calculate_metrics import calc_mc_wer

    print("[wingfaithful] loading en_core_sci_lg + UMLS linker ...")
    nlp = spacy.load("en_core_sci_lg")
    nlp.add_pipe(
        "scispacy_linker",
        config={"resolve_abbreviations": False, "linker_name": "umls"},
    )
    linker = nlp.get_pipe("scispacy_linker")

    df = pd.DataFrame(rows)
    # OG extraction, both sides — exactly as calculate_metrics.calc_dataset does
    # for predictions, and as prepare_primock57 does for reference labels.
    print("[wingfaithful] extracting concepts from REFERENCE ...")
    _, df = get_medical_term_stats(
        df, nlp=nlp, linker=linker, source_column="label",
        column_prefix="", batch_size=args.batch_size,
    )
    print("[wingfaithful] extracting concepts from HYPOTHESIS ...")
    _, df = get_medical_term_stats(
        df, nlp=nlp, linker=linker, source_column="norm_pred",
        column_prefix="pred_", batch_size=args.batch_size,
    )

    results = calc_mc_wer(df)

    out = {
        "run_dir": str(run_dir.resolve()),
        "n_consultations": len(df),
        "method": "OG get_medical_term_stats on both sides + calc_mc_wer "
                  "(symmetric underscore-joined terms, comparable to Wing Table 6)",
        "mc_wer_by_concept_group": results,
    }
    out_json = args.out_json or (run_dir / "mc_wer_wingfaithful.json")
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print()
    for r in results:
        print(f"  {r['Concept']:<14s} Overall WER = {r['Overall WER']:.4f}")
    print(f"\n[wingfaithful] wrote {out_json}")

    # Per-consultation term lists for eyeballing extraction junk (question 1).
    audit_csv = out_json.with_suffix(".terms.csv")
    df[
        ["consultation_id", "med_terms", "pred_med_terms"]
    ].to_csv(audit_csv, index=False)
    print(f"[wingfaithful] wrote {audit_csv} (ref vs hyp extracted term lists)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
