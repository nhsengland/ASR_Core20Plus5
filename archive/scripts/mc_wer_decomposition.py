#!/usr/bin/env python3
"""
Read-only MC-WER decomposition for a completed Q1 run.

Expects per-consultation wer_summary.csv under --run-dir (written by
run_q1_pipeline.py) and a run-level mc_alignment_audit.csv produced by
scripts/mc_alignment_audit.py.

Computes pooled vs macro MC-WER, error-type totals, deletion rate, and the
addressable substitution fraction. Writes one summary row to
results/mc_wer_decomposition/<channel>_summary.csv and prints two example
deletion rows from the audit CSV for qualitative review.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "results" / "mc_wer_decomposition"

WER_SUMMARY_GLOB = "wer_summary.csv"
AUDIT_CANDIDATES = (
    "mc_alignment_audit.csv",
    "mc_alignment_audit_doctor.csv",
    "mc_alignment_audit_patient.csv",
)

SUMMARY_FIELDS = [
    "channel",
    "run_dir",
    "n_consultations",
    "total_mc_substitutions",
    "total_mc_deletions",
    "total_mc_insertions",
    "audit_sub_count",
    "audit_del_count",
    "audit_ins_count",
    "s_d_i_counts_match",
    "macro_mean_mc_wer",
    "pooled_mc_wer",
    "deletion_rate",
    "insertion_count",
    "addressable_fraction",
    "n_ref_mc_total",
]


def read_csv_skip_comments(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = [line for line in f if not line.startswith("#")]
    return list(csv.DictReader(rows))


def find_wer_summaries(run_dir: Path) -> list[Path]:
    return sorted(run_dir.glob(f"**/{WER_SUMMARY_GLOB}"))


def find_audit_csv(run_dir: Path, channel: str) -> Path:
    explicit = [
        run_dir / "mc_alignment_audit.csv",
        run_dir / f"mc_alignment_audit_{channel}.csv",
    ]
    for path in explicit:
        if path.is_file():
            return path

    matches = sorted(run_dir.glob("mc_alignment_audit*.csv"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        preferred = [p for p in matches if channel in p.name.lower()]
        if len(preferred) == 1:
            return preferred[0]
        names = ", ".join(p.name for p in matches)
        raise SystemExit(
            f"multiple audit CSVs under {run_dir}: {names}. "
            "Pass --audit-csv explicitly."
        )

    for name in AUDIT_CANDIDATES:
        path = run_dir / name
        if path.is_file():
            return path

    raise SystemExit(
        f"no audit CSV found under {run_dir}. "
        "Run scripts/mc_alignment_audit.py first or pass --audit-csv."
    )


def as_float(value: str | None, field: str, source: Path) -> float:
    if value in ("", None):
        raise SystemExit(f"missing value for {field!r} in {source}")
    try:
        return float(value)
    except ValueError as exc:
        raise SystemExit(f"invalid float for {field!r}={value!r} in {source}") from exc


def as_int(value: str | None, field: str, source: Path) -> int:
    return int(as_float(value, field, source))


def load_wer_summaries(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        file_rows = read_csv_skip_comments(path)
        if not file_rows:
            raise SystemExit(f"empty wer_summary.csv: {path}")
        required = {
            "mc_substitutions",
            "mc_deletions",
            "mc_insertions",
            "mc_wer",
            "n_mc_words",
        }
        missing = required - set(file_rows[0].keys())
        if missing:
            raise SystemExit(
                f"wer_summary.csv missing columns {sorted(missing)}: {path}\n"
                f"found: {list(file_rows[0].keys())}"
            )
        rows.extend(file_rows)
    return rows


def count_audit_ops(audit_rows: list[dict[str, str]], audit_path: Path) -> dict[str, int]:
    required = {"op_type"}
    if audit_rows and "op_type" not in audit_rows[0]:
        raise SystemExit(
            f"audit CSV missing column 'op_type': {audit_path}\n"
            f"found: {list(audit_rows[0].keys())}"
        )
    counts = {"sub": 0, "del": 0, "ins": 0}
    for row in audit_rows:
        op = (row.get("op_type") or "").strip().lower()
        if op not in counts:
            raise SystemExit(f"unexpected op_type={op!r} in {audit_path}")
        counts[op] += 1
    return counts


def compute_summary(
    *,
    channel: str,
    run_dir: Path,
    audit_path: Path,
    wer_rows: list[dict[str, str]],
    audit_rows: list[dict[str, str]],
) -> dict[str, str | int | float | bool]:
    # wer_summary rows may come from many files; field validation already ran in load_wer_summaries.
    total_s = sum(int(r["mc_substitutions"]) for r in wer_rows)
    total_d = sum(int(r["mc_deletions"]) for r in wer_rows)
    total_i = sum(int(r["mc_insertions"]) for r in wer_rows)
    n_ref_mc = sum(int(r["n_mc_words"]) for r in wer_rows)
    mc_wers = [float(r["mc_wer"]) for r in wer_rows]

    audit_counts = count_audit_ops(audit_rows, audit_path)
    counts_match = (
        audit_counts["sub"] == total_s
        and audit_counts["del"] == total_d
        and audit_counts["ins"] == total_i
    )

    error_total = total_s + total_d + total_i
    pooled_mc_wer = error_total / n_ref_mc if n_ref_mc else 0.0
    macro_mean_mc_wer = sum(mc_wers) / len(mc_wers) if mc_wers else 0.0
    deletion_rate = total_d / n_ref_mc if n_ref_mc else 0.0
    addressable_fraction = total_s / error_total if error_total else 0.0

    return {
        "channel": channel,
        "run_dir": str(run_dir.resolve()),
        "n_consultations": len(wer_rows),
        "total_mc_substitutions": total_s,
        "total_mc_deletions": total_d,
        "total_mc_insertions": total_i,
        "audit_sub_count": audit_counts["sub"],
        "audit_del_count": audit_counts["del"],
        "audit_ins_count": audit_counts["ins"],
        "s_d_i_counts_match": counts_match,
        "macro_mean_mc_wer": round(macro_mean_mc_wer, 6),
        "pooled_mc_wer": round(pooled_mc_wer, 6),
        "deletion_rate": round(deletion_rate, 6),
        "insertion_count": total_i,
        "addressable_fraction": round(addressable_fraction, 6),
        "n_ref_mc_total": n_ref_mc,
    }


def print_report(summary: dict, audit_rows: list[dict[str, str]], audit_path: Path) -> None:
    print(f"=== MC-WER decomposition ({summary['channel']}) ===")
    print(f"run_dir              : {summary['run_dir']}")
    print(f"audit_csv            : {audit_path}")
    print(f"consultations        : {summary['n_consultations']}")
    print("")
    print("1. Total S / D / I (wer_summary.csv)")
    print(
        f"   S={summary['total_mc_substitutions']}  "
        f"D={summary['total_mc_deletions']}  "
        f"I={summary['total_mc_insertions']}"
    )
    print("   Audit CSV op_type counts")
    print(
        f"   sub={summary['audit_sub_count']}  "
        f"del={summary['audit_del_count']}  "
        f"ins={summary['audit_ins_count']}"
    )
    print(f"   counts match       : {summary['s_d_i_counts_match']}")
    print("")
    print(f"2. Macro-mean MC-WER : {summary['macro_mean_mc_wer']}")
    print(f"3. Pooled MC-WER     : {summary['pooled_mc_wer']}  "
          f"(= {summary['total_mc_substitutions'] + summary['total_mc_deletions'] + summary['total_mc_insertions']}"
          f" / {summary['n_ref_mc_total']})")
    print(f"4. Deletion rate     : {summary['deletion_rate']}  "
          f"(= D / N_ref_MC)")
    print(f"5. Insertion count   : {summary['insertion_count']}")
    print(f"6. Addressable frac  : {summary['addressable_fraction']}  "
          f"(= S / (S+D+I))")
    print("")
    print("Example deletion rows (audit CSV):")
    deletions = [r for r in audit_rows if (r.get("op_type") or "").strip().lower() == "del"]
    if not deletions:
        print("  (none)")
        return
    for row in deletions[:2]:
        print(
            "  - "
            f"consultation_id={row.get('consultation_id', '')}  "
            f"ref_token={row.get('ref_token', '')!r}  "
            f"ref_context={row.get('ref_context', '')!r}"
        )


def write_summary(summary: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerow({k: summary[k] for k in SUMMARY_FIELDS})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Q1 run directory containing per-consultation wer_summary.csv files.",
    )
    parser.add_argument(
        "--channel",
        choices=("doctor", "patient"),
        required=True,
        help="Channel label for the summary output filename.",
    )
    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=None,
        help="Path to mc_alignment_audit.csv (auto-discovered under --run-dir if omitted).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory for summary CSV (default: {DEFAULT_OUT_DIR}).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir: Path = args.run_dir
    if not run_dir.is_dir():
        raise SystemExit(f"run dir does not exist: {run_dir}")

    wer_paths = find_wer_summaries(run_dir)
    if not wer_paths:
        raise SystemExit(f"no wer_summary.csv files found under {run_dir}")

    audit_path = args.audit_csv or find_audit_csv(run_dir, args.channel)
    if not audit_path.is_file():
        raise SystemExit(f"audit CSV does not exist: {audit_path}")

    wer_rows = load_wer_summaries(wer_paths)
    audit_rows = read_csv_skip_comments(audit_path)

    summary = compute_summary(
        channel=args.channel,
        run_dir=run_dir,
        audit_path=audit_path,
        wer_rows=wer_rows,
        audit_rows=audit_rows,
    )

    out_path = args.out_dir / f"{args.channel}_summary.csv"
    write_summary(summary, out_path)
    print_report(summary, audit_rows, audit_path)
    print("")
    print(f"[mc_wer_decomposition] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
