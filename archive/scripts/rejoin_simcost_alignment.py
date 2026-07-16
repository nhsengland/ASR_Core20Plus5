#!/usr/bin/env python3
"""
Fix 2 re-join: rebuild mc_join_table with the similarity-graded aligner on
FROZEN run data (no re-transcription, originals never overwritten).

For every consultation directory containing reference_tagged.csv +
word_confidence.csv, this script:
  1. re-aligns with tier1_analysis.align(graded=True)   (fix 2)
  2. re-aligns with tier1_analysis.align(graded=False)  (legacy, for the delta)
  3. writes mc_join_table_simcost.csv next to the originals
  4. prints + writes a run-level comparison: per-op counts, match/sub/del
     deltas, and how many legacy substitution rows were resolved (became a
     match or a deletion under the graded aligner).

Analyse the new population without touching the original results:
  python analyse_q1.py --run_dir <run> \
      --join_glob '**/mc_join_table_simcost.csv' --out_suffix _simcost

Usage:
  python scripts/rejoin_simcost_alignment.py --run-dir results/q1/<run>/<ts>
  # segment-retagged population (fix 3):
  python scripts/rejoin_simcost_alignment.py --run-dir <run> \
      --ref-name reference_tagged_segment.csv \
      --out-name mc_join_table_segment_simcost.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tier1_analysis as t1  # noqa: E402

JOIN_FIELDS = [
    "consultation_id",
    "reference_word",
    "hypothesis_word",
    "is_correct",
    "conf_mean",
    "conf_last",
    "conf_first",
    "alignment_type",
    "med_term",
]


def read_csv_skip_comments(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = [line for line in f if not line.startswith("#")]
    return list(csv.DictReader(rows))


def as_int(value: str | int | None) -> int | None:
    if value in ("", None):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def sorted_by_index(rows: list[dict[str, str]], field: str) -> list[dict[str, str]]:
    return sorted(rows, key=lambda r: (as_int(r.get(field)) is None, as_int(r.get(field)) or 0))


def build_join_rows(
    consultation_id: str,
    ref_rows: list[dict[str, str]],
    hyp_rows: list[dict[str, str]],
    mapping: dict[int, tuple[str, int | None]],
) -> list[dict[str, str]]:
    """Same join semantics as run_q1_pipeline.build_join_table."""
    join_rows: list[dict[str, str]] = []
    for r in ref_rows:
        if not as_bool(r.get("is_medical")):
            continue
        ridx = as_int(r.get("ref_idx"))
        op, hidx = mapping.get(ridx if ridx is not None else -1, ("del", None))
        if hidx is not None:
            h = hyp_rows[hidx]
            is_correct = h.get("norm", "") == r.get("norm", "")
            join_rows.append(
                {
                    "consultation_id": consultation_id,
                    "reference_word": r.get("word", ""),
                    "hypothesis_word": h.get("word", ""),
                    "is_correct": "true" if is_correct else "false",
                    "conf_mean": h.get("conf_mean", ""),
                    "conf_last": h.get("conf_last", ""),
                    "conf_first": h.get("conf_first", ""),
                    "alignment_type": op,
                    "med_term": r.get("med_term", ""),
                }
            )
        else:
            join_rows.append(
                {
                    "consultation_id": consultation_id,
                    "reference_word": r.get("word", ""),
                    "hypothesis_word": "",
                    "is_correct": "false",
                    "conf_mean": "",
                    "conf_last": "",
                    "conf_first": "",
                    "alignment_type": "del",
                    "med_term": r.get("med_term", ""),
                }
            )
    return join_rows


def op_counts(rows: list[dict[str, str]]) -> dict[str, int]:
    counts = {"match": 0, "sub": 0, "del": 0}
    for r in rows:
        counts[r["alignment_type"]] = counts.get(r["alignment_type"], 0) + 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--ref-name", default="reference_tagged.csv")
    ap.add_argument("--hyp-name", default="word_confidence.csv")
    ap.add_argument("--out-name", default="mc_join_table_simcost.csv")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    run_dir: Path = args.run_dir
    dirs = sorted(
        p.parent
        for p in run_dir.glob(f"**/{args.ref_name}")
        if (p.parent / args.hyp_name).exists()
    )
    if not dirs:
        raise SystemExit(f"no consultations with {args.ref_name} + {args.hyp_name} under {run_dir}")

    totals_old = {"match": 0, "sub": 0, "del": 0}
    totals_new = {"match": 0, "sub": 0, "del": 0}
    resolved_to_match = resolved_to_del = match_regressions = 0
    per_consultation = []

    for d in dirs:
        ref_rows = sorted_by_index(read_csv_skip_comments(d / args.ref_name), "ref_idx")
        hyp_rows = sorted_by_index(read_csv_skip_comments(d / args.hyp_name), "hyp_idx")
        ref_norms = [r.get("norm", "") for r in ref_rows]
        hyp_norms = [h.get("norm", "") for h in hyp_rows]
        cid = d.name

        map_old = t1.align(ref_norms, hyp_norms, graded=False)
        map_new = t1.align(ref_norms, hyp_norms, graded=True)
        rows_old = build_join_rows(cid, ref_rows, hyp_rows, map_old)
        rows_new = build_join_rows(cid, ref_rows, hyp_rows, map_new)

        # Rows are ref-keyed in the same order, so they pair 1:1.
        for old, new in zip(rows_old, rows_new):
            if old["alignment_type"] == "sub" and new["alignment_type"] == "match":
                resolved_to_match += 1
            elif old["alignment_type"] == "sub" and new["alignment_type"] == "del":
                resolved_to_del += 1
            elif old["alignment_type"] == "match" and new["alignment_type"] != "match":
                match_regressions += 1

        co, cn = op_counts(rows_old), op_counts(rows_new)
        for k in totals_old:
            totals_old[k] += co.get(k, 0)
            totals_new[k] += cn.get(k, 0)
        per_consultation.append({"consultation_id": cid, "old": co, "new": cn})

        out_csv = d / args.out_name
        if out_csv.exists() and not args.overwrite:
            raise SystemExit(f"refusing to overwrite {out_csv} (use --overwrite)")
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            f.write("# aligner=similarity-graded substitution cost (fix 2); "
                    f"threshold={t1.SIM_SUB_THRESHOLD}, unrelated_cost={t1.UNRELATED_SUB_COST}\n")
            w = csv.DictWriter(f, fieldnames=JOIN_FIELDS)
            w.writeheader()
            w.writerows(rows_new)

    summary = {
        "run_dir": str(run_dir),
        "n_consultations": len(dirs),
        "op_counts_legacy": totals_old,
        "op_counts_simcost": totals_new,
        "legacy_subs_resolved_to_match": resolved_to_match,
        "legacy_subs_resolved_to_del": resolved_to_del,
        "legacy_matches_regressed": match_regressions,
        "per_consultation": per_consultation,
    }
    out_json = run_dir / "simcost_rejoin_comparison.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== fix 2 re-join: legacy vs similarity-graded aligner ===")
    print(f"consultations                 : {len(dirs)}")
    print(f"ops legacy   (match/sub/del)  : {totals_old['match']}/{totals_old['sub']}/{totals_old['del']}")
    print(f"ops simcost  (match/sub/del)  : {totals_new['match']}/{totals_new['sub']}/{totals_new['del']}")
    print(f"legacy subs -> match          : {resolved_to_match}  (recovered misassignments)")
    print(f"legacy subs -> del            : {resolved_to_del}  (hallucination-absorbed words, conf detached)")
    print(f"legacy matches regressed      : {match_regressions}  (MUST be 0)")
    print(f"[rejoin] wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
