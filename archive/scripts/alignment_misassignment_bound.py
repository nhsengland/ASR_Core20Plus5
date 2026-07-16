#!/usr/bin/env python3
"""
Bound the impact of alignment misassignment (fix 2) WITHOUT changing the aligner.

For each medical reference word that the pipeline scored as a substitution
(aligned hypothesis word != reference word), check whether the IDENTICAL
normalised word exists in the hypothesis within +/-window positions of the
aligned index. Every such row is a candidate 'prescription <-> across' case:
the word was likely transcribed correctly but the global Levenshtein path
paired it with a neighbour, corrupting both the is_correct label and the
confidence attached to it.

Reads existing per-consultation reference_tagged.csv + word_confidence.csv
(read-only), re-runs the same deterministic alignment as the pipeline, and
reports:
  - the bound: n suspect rows / n substitution rows / n incorrect rows
  - up to --n-examples printed rows: ref word, wrongly-paired hyp word (+conf),
    the nearby matching hyp word (+conf), and offset.

Usage (on AWS, per run dir):
  python scripts/alignment_misassignment_bound.py --run-dir results/q1/<run>/<ts>
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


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


def sorted_by_index(rows: list[dict[str, str]], index_field: str) -> list[dict[str, str]]:
    return sorted(
        rows,
        key=lambda row: (
            as_int(row.get(index_field)) is None,
            as_int(row.get(index_field)) or 0,
        ),
    )


def align(ref_norms: list[str], hyp_norms: list[str]) -> dict[int, tuple[str, int | None]]:
    """Global Levenshtein alignment, identical to tier1_analysis.align /
    mc_alignment_audit.align (duplicated here to stay dependency-free)."""
    m, n = len(ref_norms), len(hyp_norms)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    bt = [[""] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i
        bt[i][0] = "D"
    for j in range(1, n + 1):
        dp[0][j] = j
        bt[0][j] = "I"
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            match = ref_norms[i - 1] == hyp_norms[j - 1]
            sub = dp[i - 1][j - 1] + (0 if match else 1)
            dele = dp[i - 1][j] + 1
            ins = dp[i][j - 1] + 1
            best = min(sub, dele, ins)
            dp[i][j] = best
            if best == sub:
                bt[i][j] = "M" if match else "S"
            elif best == dele:
                bt[i][j] = "D"
            else:
                bt[i][j] = "I"
    mapping: dict[int, tuple[str, int | None]] = {}
    i, j = m, n
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in {"M", "S"}:
            mapping[i - 1] = ("match" if op == "M" else "sub", j - 1)
            i -= 1
            j -= 1
        elif op == "D":
            mapping[i - 1] = ("del", None)
            i -= 1
        elif op == "I":
            j -= 1
        else:
            if i > 0:
                i -= 1
            elif j > 0:
                j -= 1
    return mapping

EXAMPLE_FIELDS = [
    "consultation_id",
    "ref_idx",
    "ref_word",
    "aligned_hyp_word",
    "aligned_conf_mean",
    "nearby_match_word",
    "nearby_match_conf_mean",
    "offset",
]


def analyse_consultation(directory: Path, window: int) -> tuple[dict, list[dict]]:
    ref_rows = sorted_by_index(read_csv_skip_comments(directory / "reference_tagged.csv"), "ref_idx")
    hyp_rows = sorted_by_index(read_csv_skip_comments(directory / "word_confidence.csv"), "hyp_idx")
    ref_norms = [r.get("norm", "") for r in ref_rows]
    hyp_norms = [h.get("norm", "") for h in hyp_rows]
    mapping = align(ref_norms, hyp_norms)

    n_med = n_sub = n_del = n_suspect = 0
    examples: list[dict] = []

    for r in ref_rows:
        if not as_bool(r.get("is_medical")):
            continue
        n_med += 1
        ridx = as_int(r.get("ref_idx"))
        op, hidx = mapping.get(ridx if ridx is not None else -1, ("del", None))
        if hidx is None:
            n_del += 1
            continue
        if op != "sub":
            continue
        n_sub += 1

        rnorm = r.get("norm", "")
        lo = max(0, hidx - window)
        hi = min(len(hyp_rows), hidx + window + 1)
        for j in range(lo, hi):
            if j != hidx and hyp_norms[j] == rnorm and rnorm:
                n_suspect += 1
                examples.append(
                    {
                        "consultation_id": directory.name,
                        "ref_idx": ridx,
                        "ref_word": r.get("word", ""),
                        "aligned_hyp_word": hyp_rows[hidx].get("word", ""),
                        "aligned_conf_mean": hyp_rows[hidx].get("conf_mean", ""),
                        "nearby_match_word": hyp_rows[j].get("word", ""),
                        "nearby_match_conf_mean": hyp_rows[j].get("conf_mean", ""),
                        "offset": j - hidx,
                    }
                )
                break

    stats = {"n_med": n_med, "n_sub": n_sub, "n_del": n_del, "n_suspect": n_suspect}
    return stats, examples


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--n-examples", type=int, default=50)
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Write ALL suspect rows here (default: <run-dir>/alignment_misassignment_bound.csv)",
    )
    args = ap.parse_args()

    run_dir: Path = args.run_dir
    dirs = sorted(
        p.parent
        for p in run_dir.glob("**/reference_tagged.csv")
        if (p.parent / "word_confidence.csv").exists()
    )
    if not dirs:
        raise SystemExit(f"no consultations with reference_tagged + word_confidence under {run_dir}")

    totals = {"n_med": 0, "n_sub": 0, "n_del": 0, "n_suspect": 0}
    all_examples: list[dict] = []
    for d in dirs:
        stats, examples = analyse_consultation(d, args.window)
        for k in totals:
            totals[k] += stats[k]
        all_examples.extend(examples)

    n_incorrect = totals["n_sub"] + totals["n_del"]
    print(f"=== alignment misassignment bound (window=+/-{args.window}) ===")
    print(f"run_dir                    : {run_dir}")
    print(f"consultations              : {len(dirs)}")
    print(f"medical ref words          : {totals['n_med']}")
    print(f"  substitutions            : {totals['n_sub']}")
    print(f"  deletions                : {totals['n_del']}")
    print(f"suspect misassignments     : {totals['n_suspect']}")
    if totals["n_sub"]:
        print(f"  as % of substitutions    : {100 * totals['n_suspect'] / totals['n_sub']:.1f}%")
    if n_incorrect:
        print(f"  as % of incorrect rows   : {100 * totals['n_suspect'] / n_incorrect:.1f}%")
    print()
    print(f"First {min(args.n_examples, len(all_examples))} suspect rows "
          "(ref word was in hyp nearby, but paired with something else):")
    for e in all_examples[: args.n_examples]:
        print(
            f"  {e['consultation_id']} | REF '{e['ref_word']}' paired with "
            f"'{e['aligned_hyp_word']}' (conf {e['aligned_conf_mean']}) but "
            f"'{e['nearby_match_word']}' (conf {e['nearby_match_conf_mean']}) "
            f"exists at offset {e['offset']:+d}"
        )

    out_csv = args.out_csv or (run_dir / "alignment_misassignment_bound.csv")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXAMPLE_FIELDS)
        w.writeheader()
        w.writerows(all_examples)
    print(f"\n[bound] wrote {out_csv} ({len(all_examples)} suspect rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
