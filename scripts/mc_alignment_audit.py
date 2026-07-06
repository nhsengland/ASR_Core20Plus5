#!/usr/bin/env python3
"""
Audit MC-token alignment errors for a doctor-channel Q1 run.

The MC token sequence construction mirrors run_q1_pipeline.compute_wer_summary:
  - reference MC tokens come from each reference row where is_medical is true,
    using (med_term or norm), lowercased, with spaces inside terms replaced by
    underscores after comma splitting;
  - hypothesis MC tokens come from the full-reference/full-hypothesis alignment:
    for each medical reference row with an aligned hypothesis word, append that
    hypothesis row's norm.

The script reads existing per-consultation CSVs only. It writes the audit CSV to
stdout by default, or to a new file when --out-csv is provided.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, TextIO

import jiwer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = ROOT / "results" / "q1"
OUTPUT_FIELDS = [
    "consultation_id",
    "op_type",
    "ref_token",
    "hyp_token",
    "conf_mean",
    "ref_context",
    "hyp_context",
]


@dataclass(frozen=True)
class TokenMeta:
    ref_idx: int | None = None
    hyp_idx: int | None = None
    conf_mean: str = ""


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
    """Global Levenshtein alignment matching tier1_analysis.align."""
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


def transform_term_to_tokens(term: str) -> list[str]:
    if str(term).strip() == "":
        return []
    return [
        part.strip().replace(" ", "_").lower()
        for part in str(term).split(",")
        if part.strip()
    ]


def consultation_id_from(directory: Path, join_rows: list[dict[str, str]]) -> str:
    for row in join_rows:
        cid = row.get("consultation_id", "").strip()
        if cid:
            return cid
    return directory.name


def channel_matches(directory: Path, consultation_id: str, channel: str) -> bool:
    if channel == "any":
        return True
    text = f"{consultation_id} {directory}".lower()
    opposite = "patient" if channel == "doctor" else "doctor"
    if channel in text:
        return True
    if opposite in text:
        return False
    # Some Q1 runs are already channel-specific but use bare consultation IDs.
    return True


def discover_consultations(run_dir: Path, channel: str) -> list[Path]:
    candidates: list[Path] = []
    for ref_csv in sorted(run_dir.rglob("reference_tagged.csv")):
        directory = ref_csv.parent
        if not (directory / "word_confidence.csv").exists():
            continue
        if not (directory / "mc_join_table.csv").exists():
            continue
        join_rows = read_csv_skip_comments(directory / "mc_join_table.csv")
        cid = consultation_id_from(directory, join_rows)
        if channel_matches(directory, cid, channel):
            candidates.append(directory)
    return candidates


def token_context(rows: list[dict[str, str]], idx: int | None, window: int) -> str:
    if idx is None or not rows:
        return ""
    idx = max(0, min(idx, len(rows) - 1))
    start = max(0, idx - window)
    end = min(len(rows), idx + window + 1)
    return " ".join(row.get("norm") or row.get("word", "") for row in rows[start:end])


def nearest_meta(metas: list[TokenMeta], preferred_idx: int) -> TokenMeta | None:
    if not metas:
        return None
    idx = max(0, min(preferred_idx, len(metas) - 1))
    return metas[idx]


def first_alignment(output: object) -> Iterable[object]:
    alignments = getattr(output, "alignments")
    if alignments and isinstance(alignments[0], list):
        return alignments[0]
    return alignments


def mc_sequences(
    ref_rows: list[dict[str, str]],
    hyp_rows: list[dict[str, str]],
    join_rows: list[dict[str, str]],
) -> tuple[list[str], list[TokenMeta], list[str], list[TokenMeta]]:
    ref_norms = [row.get("norm", "") for row in ref_rows]
    hyp_norms = [row.get("norm", "") for row in hyp_rows]
    mapping = align(ref_norms, hyp_norms)

    join_by_ref_order = iter(join_rows)
    ref_tokens: list[str] = []
    ref_metas: list[TokenMeta] = []
    hyp_tokens: list[str] = []
    hyp_metas: list[TokenMeta] = []

    for ref_row in ref_rows:
        if not as_bool(ref_row.get("is_medical")):
            continue

        join_row = next(join_by_ref_order, {})
        ref_idx = as_int(ref_row.get("ref_idx"))
        ref_term = (ref_row.get("med_term") or ref_row.get("norm") or "").lower().strip()
        for token in transform_term_to_tokens(ref_term):
            ref_tokens.append(token)
            ref_metas.append(TokenMeta(ref_idx=ref_idx))

        _, hyp_idx = mapping.get(ref_idx if ref_idx is not None else -1, ("del", None))
        if hyp_idx is None:
            continue

        hyp_row = hyp_rows[hyp_idx]
        hyp_term = hyp_row.get("norm", "").lower().strip()
        conf_mean = join_row.get("conf_mean") or join_row.get("confidence", "")
        for token in transform_term_to_tokens(hyp_term):
            hyp_tokens.append(token)
            hyp_metas.append(TokenMeta(hyp_idx=hyp_idx, conf_mean=conf_mean))

    return ref_tokens, ref_metas, hyp_tokens, hyp_metas


def rows_for_consultation(directory: Path, context_window: int) -> list[dict[str, str]]:
    ref_rows = sorted_by_index(read_csv_skip_comments(directory / "reference_tagged.csv"), "ref_idx")
    hyp_rows = sorted_by_index(read_csv_skip_comments(directory / "word_confidence.csv"), "hyp_idx")
    join_rows = read_csv_skip_comments(directory / "mc_join_table.csv")
    consultation_id = consultation_id_from(directory, join_rows)

    ref_tokens, ref_metas, hyp_tokens, hyp_metas = mc_sequences(ref_rows, hyp_rows, join_rows)
    if not ref_tokens and not hyp_tokens:
        return []

    output = jiwer.process_words([" ".join(ref_tokens)], [" ".join(hyp_tokens)])
    audit_rows: list[dict[str, str]] = []
    op_map = {
        "substitute": "sub",
        "substitution": "sub",
        "delete": "del",
        "deletion": "del",
        "insert": "ins",
        "insertion": "ins",
    }

    for chunk in first_alignment(output):
        chunk_type = getattr(chunk, "type")
        if chunk_type in {"equal", "match"}:
            continue
        op_type = op_map.get(chunk_type, chunk_type)

        ref_start = getattr(chunk, "ref_start_idx")
        ref_end = getattr(chunk, "ref_end_idx")
        hyp_start = getattr(chunk, "hyp_start_idx")
        hyp_end = getattr(chunk, "hyp_end_idx")
        refs = ref_tokens[ref_start:ref_end]
        hyps = hyp_tokens[hyp_start:hyp_end]

        if op_type == "sub":
            n_rows = max(len(refs), len(hyps))
        else:
            n_rows = len(refs) if op_type == "del" else len(hyps)

        for offset in range(n_rows):
            ref_token = refs[offset] if offset < len(refs) else ""
            hyp_token = hyps[offset] if offset < len(hyps) else ""
            row_op = op_type
            if op_type == "sub" and not ref_token:
                row_op = "ins"
            elif op_type == "sub" and not hyp_token:
                row_op = "del"

            ref_meta = (
                ref_metas[ref_start + offset]
                if ref_start + offset < len(ref_metas)
                else nearest_meta(ref_metas, ref_start)
            )
            hyp_meta = (
                hyp_metas[hyp_start + offset]
                if hyp_start + offset < len(hyp_metas)
                else nearest_meta(hyp_metas, hyp_start)
            )

            audit_rows.append(
                {
                    "consultation_id": consultation_id,
                    "op_type": row_op,
                    "ref_token": ref_token,
                    "hyp_token": hyp_token,
                    "conf_mean": hyp_meta.conf_mean if row_op == "sub" and hyp_meta else "",
                    "ref_context": token_context(
                        ref_rows, ref_meta.ref_idx if ref_meta else None, context_window
                    ),
                    "hyp_context": token_context(
                        hyp_rows, hyp_meta.hyp_idx if hyp_meta else None, context_window
                    ),
                }
            )

    return audit_rows


def write_output(rows: list[dict[str, str]], out_file: TextIO) -> None:
    writer = csv.DictWriter(out_file, fieldnames=OUTPUT_FIELDS)
    writer.writeheader()
    writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Root containing per-consultation Q1 output directories.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Write audit CSV to this new file. Defaults to stdout.",
    )
    parser.add_argument(
        "--channel",
        choices=("doctor", "patient", "any"),
        default="doctor",
        help="Filter by channel marker when paths or consultation IDs include one.",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=8,
        help="Number of surrounding normalized words to include on each side.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing --out-csv if it already exists.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir: Path = args.run_dir
    if not run_dir.exists():
        raise SystemExit(f"run dir does not exist: {run_dir}")

    consultation_dirs = discover_consultations(run_dir, args.channel)
    if not consultation_dirs:
        raise SystemExit(
            "no consultation directories found with reference_tagged.csv, "
            "word_confidence.csv, and mc_join_table.csv"
        )

    rows: list[dict[str, str]] = []
    for directory in consultation_dirs:
        rows.extend(rows_for_consultation(directory, args.context_window))

    if args.out_csv is None:
        write_output(rows, sys.stdout)
        return 0

    out_csv: Path = args.out_csv
    if out_csv.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing file: {out_csv}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        write_output(rows, f)
    print(f"[mc_alignment_audit] wrote {out_csv} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
