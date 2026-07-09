#!/usr/bin/env python3
"""
Re-tag references with segment-aware NER and re-join against EXISTING hypothesis
words, reporting old-vs-new N and word-level error rate per consultation.

Why this exists (fix 3 isolation):
  Segment-aware NER changes the POPULATION — which reference words count as
  medical, hence the join-table rows, N, the error rate, and the AUROC sample.
  To make that delta explainable on its own, the hypothesis side (ASR output,
  confidences) is NOT re-run: we reuse word_confidence.csv from the original run
  and only replace the reference tagging + alignment + join. Metric changes
  (fix 1) must be applied separately, never mixed into this comparison.

Old side  : read from the run's existing reference_tagged.csv / mc_join_table.csv
            (flat whole-transcript NER).
New side  : re-tagged from the consultation TextGrid via
            dataset_prepare.medical_ner.tag_words_from_segments (NER per TextGrid
            interval, punctuation kept for NER input), re-aligned with the same
            tier1_analysis.align, re-joined with the same join logic.

Outputs per consultation dir (never overwrites originals):
  reference_tagged_segment.csv   new tagging
  mc_join_table_segment.csv      new join table (same schema as mc_join_table.csv)
Run-level:
  segment_retag_comparison.csv   old vs new N / error rate per consultation
  segment_retag_comparison.json  + term-level diff (removed/added med_terms)

AWS/Linux ONLY: requires scispaCy + en_core_sci_lg + UMLS linker (blocked on
macOS arm64, see logs/primock57_smoke_test/stage4_mcwer_blocker.md).

Usage:
  python scripts/retag_rejoin_segment_ner.py \
      --run-dir results/q1/<timestamp> \
      --transcripts-dir logs/primock57_smoke_test/primock57/transcripts \
      --channel doctor
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import tier1_analysis as t1  # noqa: E402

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
]
REF_FIELDS = ["ref_idx", "word", "norm", "is_medical", "med_term", "cui"]
LINKER_SCORE_THRESHOLD = 0.70


def read_csv_skip_comments(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = [line for line in f if not line.startswith("#")]
    return list(csv.DictReader(rows))


def load_d_configs() -> dict:
    import yaml

    with open(ROOT / "configs.yaml") as f:
        return yaml.safe_load(f)["dataset"]


def find_textgrid(transcripts_dir: Path, cid: str, channel: str) -> Path | None:
    candidates = [
        transcripts_dir / f"{cid}.TextGrid",
        transcripts_dir / f"{cid}_{channel}.TextGrid",
    ]
    # cid may already embed the channel (e.g. day1_consultation01_doctor)
    for c in candidates:
        if c.exists():
            return c
    return None


def textgrid_segments(tg_path: Path) -> list[str]:
    """One NER segment per TextGrid interval, PriMock tags stripped."""
    segments = []
    for interval in t1.extract_textgrid_intervals(tg_path):
        seg = t1.strip_primock_tags(interval)
        if seg:
            segments.append(seg)
    return segments


def word_level_counts(join_rows: list[dict]) -> tuple[int, int, int]:
    """(N, subs, dels) — same definition as scripts/mc_wer_wordlevel.py."""
    n = len(join_rows)
    dels = sum(1 for r in join_rows if not (r.get("hypothesis_word") or "").strip())
    subs = sum(
        1
        for r in join_rows
        if (r.get("hypothesis_word") or "").strip()
        and str(r.get("is_correct", "")).strip().lower() != "true"
    )
    return n, subs, dels


def build_join_rows(cid: str, ref_rows: list[dict], hyp_rows: list[dict]) -> list[dict]:
    """Mirror run_q1_pipeline.build_join_table on re-tagged references."""
    mapping = t1.align([r["norm"] for r in ref_rows], [h["norm"] for h in hyp_rows])
    join_rows: list[dict] = []
    for r in ref_rows:
        if not r["is_medical"]:
            continue
        op, hidx = mapping.get(r["ref_idx"], ("del", None))
        if hidx is not None:
            h = hyp_rows[hidx]
            join_rows.append(
                {
                    "consultation_id": cid,
                    "reference_word": r["word"],
                    "hypothesis_word": h["word"],
                    "CUI": r.get("cui", ""),
                    "is_correct": "true" if h["norm"] == r["norm"] else "false",
                    "conf_mean": h.get("conf_mean", ""),
                    "conf_last": h.get("conf_last", ""),
                    "conf_first": h.get("conf_first", ""),
                    "alignment_type": op,
                    "med_term": r["med_term"],
                }
            )
        else:
            join_rows.append(
                {
                    "consultation_id": cid,
                    "reference_word": r["word"],
                    "hypothesis_word": "",
                    "CUI": r.get("cui", ""),
                    "is_correct": "false",
                    "conf_mean": "",
                    "conf_last": "",
                    "conf_first": "",
                    "alignment_type": "del",
                    "med_term": r["med_term"],
                }
            )
    return join_rows


def write_csv(path: Path, headers: list[str], fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        for h in headers:
            f.write(f"# {h}\n")
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True,
                    help="Q1 run dir containing per-consultation output folders.")
    ap.add_argument("--transcripts-dir", type=Path, required=True,
                    help="Dir with PriMock57 .TextGrid files.")
    ap.add_argument("--channel", choices=("doctor", "patient"), default="doctor")
    ap.add_argument("--score-threshold", type=float, default=LINKER_SCORE_THRESHOLD)
    args = ap.parse_args()

    try:
        import spacy
        import scispacy  # noqa: F401
        from scispacy.linking import EntityLinker  # noqa: F401
    except ImportError as e:
        print(f"BLOCKED: scispaCy/UMLS unavailable ({e}). Run on AWS/Linux.", file=sys.stderr)
        return 1

    from dataset_prepare.medical_ner import tag_words_from_segments

    d_configs = load_d_configs()

    print("[retag] loading scispaCy en_core_sci_lg + UMLS linker ...")
    nlp = spacy.load("en_core_sci_lg")
    nlp.add_pipe("scispacy_linker", config={"resolve_abbreviations": False, "linker_name": "umls"})
    linker = nlp.get_pipe("scispacy_linker")

    consultation_dirs = sorted(
        p.parent for p in args.run_dir.rglob("reference_tagged.csv")
        if (p.parent / "word_confidence.csv").exists()
        and (p.parent / "mc_join_table.csv").exists()
    )
    if not consultation_dirs:
        raise SystemExit(f"no consultation folders with required CSVs under {args.run_dir}")

    comparison: list[dict] = []
    term_diffs: dict[str, dict] = {}

    for cdir in consultation_dirs:
        cid = cdir.name
        tg = find_textgrid(args.transcripts_dir, cid, args.channel)
        if tg is None:
            print(f"[retag] SKIP {cid}: no TextGrid found in {args.transcripts_dir}")
            continue

        # --- old side: existing flat-NER outputs, untouched ---
        old_ref = read_csv_skip_comments(cdir / "reference_tagged.csv")
        old_join = read_csv_skip_comments(cdir / "mc_join_table.csv")
        old_n, old_subs, old_dels = word_level_counts(old_join)
        old_terms = sorted(
            {r["med_term"].strip() for r in old_ref
             if str(r.get("is_medical", "")).strip().lower() == "true" and r.get("med_term", "").strip()}
        )

        # --- new side: segment-aware re-tag, re-join vs EXISTING hyp words ---
        hyp_rows = read_csv_skip_comments(cdir / "word_confidence.csv")
        segments = textgrid_segments(tg)
        words, norms, is_med, med_hit, cui_hit = tag_words_from_segments(
            nlp,
            linker,
            segments,
            d_configs,
            score_threshold=args.score_threshold,
            normalise=t1.normalise_word,
        )
        new_ref = [
            {"ref_idx": i, "word": w, "norm": n, "is_medical": m, "med_term": t, "cui": c}
            for i, (w, n, m, t, c) in enumerate(zip(words, norms, is_med, med_hit, cui_hit))
        ]
        new_join = build_join_rows(cid, new_ref, hyp_rows)
        new_n, new_subs, new_dels = word_level_counts(new_join)
        new_terms = sorted({r["med_term"].strip() for r in new_ref if r["is_medical"] and r["med_term"].strip()})

        headers = [
            f"retag=segment-aware NER per TextGrid interval (threshold={args.score_threshold})",
            "hypothesis=UNCHANGED word_confidence.csv from original run",
            f"textgrid={tg}",
        ]
        write_csv(
            cdir / "reference_tagged_segment.csv",
            headers,
            REF_FIELDS,
            [{**r, "is_medical": "true" if r["is_medical"] else "false"} for r in new_ref],
        )
        write_csv(cdir / "mc_join_table_segment.csv", headers, JOIN_FIELDS, new_join)

        old_rate = (old_subs + old_dels) / old_n if old_n else 0.0
        new_rate = (new_subs + new_dels) / new_n if new_n else 0.0
        comparison.append(
            {
                "consultation_id": cid,
                "old_N": old_n,
                "new_N": new_n,
                "old_subs": old_subs,
                "old_dels": old_dels,
                "new_subs": new_subs,
                "new_dels": new_dels,
                "old_error_rate": round(old_rate, 4),
                "new_error_rate": round(new_rate, 4),
                "old_ref_words": len(old_ref),
                "new_ref_words": len(new_ref),
            }
        )
        term_diffs[cid] = {
            "removed_terms": sorted(set(old_terms) - set(new_terms)),
            "added_terms": sorted(set(new_terms) - set(old_terms)),
            "kept_terms": sorted(set(old_terms) & set(new_terms)),
        }
        print(
            f"[retag] {cid}: N {old_n} -> {new_n}, "
            f"error rate {old_rate:.4f} -> {new_rate:.4f}, "
            f"terms -{len(term_diffs[cid]['removed_terms'])} +{len(term_diffs[cid]['added_terms'])}"
        )

    if not comparison:
        raise SystemExit("nothing processed (no TextGrids matched)")

    tot = {
        k: sum(row[k] for row in comparison)
        for k in ("old_N", "new_N", "old_subs", "old_dels", "new_subs", "new_dels")
    }
    pooled_old = (tot["old_subs"] + tot["old_dels"]) / tot["old_N"] if tot["old_N"] else 0.0
    pooled_new = (tot["new_subs"] + tot["new_dels"]) / tot["new_N"] if tot["new_N"] else 0.0

    out_csv = args.run_dir / "segment_retag_comparison.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comparison[0].keys()))
        w.writeheader()
        w.writerows(comparison)

    out_json = args.run_dir / "segment_retag_comparison.json"
    out_json.write_text(
        json.dumps(
            {
                "note": (
                    "Fix 3 isolation: hypothesis words/confidences reused from original run; "
                    "only reference tagging + alignment + join recomputed. Word-level error "
                    "rate = (subs+dels)/N per mc_wer_wordlevel.py. AUROC must be recomputed "
                    "on mc_join_table_segment.csv (population changed)."
                ),
                "pooled": {
                    "old_N": tot["old_N"],
                    "new_N": tot["new_N"],
                    "old_error_rate": round(pooled_old, 4),
                    "new_error_rate": round(pooled_new, 4),
                },
                "per_consultation": comparison,
                "term_diffs": term_diffs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n[retag] pooled: N {tot['old_N']} -> {tot['new_N']}, "
          f"error rate {pooled_old:.4f} -> {pooled_new:.4f}")
    print(f"[retag] wrote {out_csv}")
    print(f"[retag] wrote {out_json}")
    print("[retag] next: rerun analyse_q1.py pointing at mc_join_table_segment.csv for the new AUROC.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
