#!/usr/bin/env python3
"""
Rebuild mc_concept_join_table.csv from existing word-level mc_join_table.csv
(no re-transcription, no torch/scispaCy needed).

Adds concept_id to word tables if missing (contiguous rows sharing
med_term+CUI within a consultation).

Usage:
  python scripts/rebuild_concept_join.py --run-dir results/q1/<ts>
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import OrderedDict
from pathlib import Path

CONCEPT_JOIN_FIELDS = [
    "consultation_id",
    "concept_id",
    "med_term",
    "CUI",
    "n_words",
    "reference_words",
    "hypothesis_words",
    "is_correct",
    "conf_mean",
    "conf_min",
    "conf_last",
    "conf_first",
    "alignment_types",
    "n_deletions",
]

JOIN_FIELDS = [
    "consultation_id",
    "reference_word",
    "hypothesis_word",
    "CUI",
    "is_correct",
    "conf_mean",
    "conf_last",
    "conf_first",
    "alignment_type",
    "med_term",
    "concept_id",
]


def read_csv_skip_comments(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    headers: list[str] = []
    body: list[str] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                headers.append(line.rstrip("\n"))
            else:
                body.append(line)
    return headers, list(csv.DictReader(body))


def ensure_concept_ids(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    if rows and all((r.get("concept_id") or "").strip() for r in rows):
        return rows
    out: list[dict[str, str]] = []
    serial = 0
    prev_key: tuple[str, str, str] | None = None
    for r in rows:
        cid = r.get("consultation_id", "")
        term = (r.get("med_term") or "").strip().lower()
        cui = (r.get("CUI") or r.get("cui") or "").strip()
        key = (cid, term, cui)
        if key != prev_key or not term:
            serial += 1
            prev_key = key if term else None
        nr = dict(r)
        nr["concept_id"] = f"{cid}::c{serial}"
        out.append(nr)
    return out


def _geo_mean_conf(values: list[float]) -> float | None:
    if not values:
        return None
    logs = [math.log(max(v, 1e-12)) for v in values]
    return round(math.exp(sum(logs) / len(logs)), 6)


def build_concept_join_table(word_join_rows: list[dict]) -> list[dict]:
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for row in word_join_rows:
        cid = row.get("concept_id") or ""
        if not cid:
            cid = f"{row.get('consultation_id','')}::{row.get('reference_word','')}:{len(groups)}"
        groups.setdefault(cid, []).append(row)

    out: list[dict] = []
    for concept_id, members in groups.items():
        ref_words = [m.get("reference_word", "") for m in members]
        hyp_words = [m.get("hypothesis_word", "") for m in members]
        ops = [m.get("alignment_type", "") for m in members]
        n_del = sum(
            1
            for m in members
            if m.get("alignment_type") == "del" or not (m.get("hypothesis_word") or "").strip()
        )
        all_correct = all(str(m.get("is_correct", "")).lower() == "true" for m in members)

        def _floats(field: str) -> list[float]:
            vals: list[float] = []
            for m in members:
                v = m.get(field, "")
                if v in ("", None):
                    continue
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    continue
            return vals

        means = _floats("conf_mean")
        lasts = _floats("conf_last")
        firsts = _floats("conf_first")
        conf_mean = _geo_mean_conf(means)
        conf_min = round(min(means), 6) if means else None
        conf_last = _geo_mean_conf(lasts)
        conf_first = _geo_mean_conf(firsts)

        out.append(
            {
                "consultation_id": members[0].get("consultation_id", ""),
                "concept_id": concept_id,
                "med_term": members[0].get("med_term", ""),
                "CUI": members[0].get("CUI", ""),
                "n_words": len(members),
                "reference_words": " ".join(ref_words),
                "hypothesis_words": " ".join(w for w in hyp_words if w),
                "is_correct": "true" if all_correct else "false",
                "conf_mean": "" if conf_mean is None else conf_mean,
                "conf_min": "" if conf_min is None else conf_min,
                "conf_last": "" if conf_last is None else conf_last,
                "conf_first": "" if conf_first is None else conf_first,
                "alignment_types": "|".join(ops),
                "n_deletions": n_del,
            }
        )
    return out


def write_csv(path: Path, comment_headers: list[str], fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        for h in comment_headers:
            if not h.startswith("#"):
                h = f"# {h}"
            f.write(h + "\n")
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--join-name", default="mc_join_table.csv")
    ap.add_argument("--out-name", default="mc_concept_join_table.csv")
    args = ap.parse_args()

    paths = sorted(args.run_dir.glob(f"**/{args.join_name}"))
    if not paths:
        raise SystemExit(f"no {args.join_name} under {args.run_dir}")

    n_concepts = 0
    for p in paths:
        headers, rows = read_csv_skip_comments(p)
        rows = ensure_concept_ids(rows)
        write_csv(p, headers, JOIN_FIELDS, rows)

        concept_rows = build_concept_join_table(rows)
        out = p.parent / args.out_name
        write_csv(out, headers, CONCEPT_JOIN_FIELDS, concept_rows)
        n_concepts += len(concept_rows)
        print(f"  {p.parent.name}: {len(rows)} words -> {len(concept_rows)} concepts -> {out.name}")

    print(f"[rebuild_concept_join] consultations={len(paths)} total_concepts={n_concepts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
