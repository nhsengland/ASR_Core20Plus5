#!/usr/bin/env python3
"""
Whisper MC-confidence case-study pipeline (clean entrypoint).

Stages:
  1. Audio + Silero VAD (optional)
  2. run_inference_WP — whisper-timestamped + logprob capture
  3. Wing pre_process_transcript (ref + hyp)
  4. confidence_extraction_WP — conf_mean / last / first
  5. MC_extraction — segment and/or flat UMLS tagging
  6. MC_confidence_alignment — graded and/or flat join + concept rollup
  7. ASR_metrics — WER, Wing MC-WER, Metric 1/2, S/D/I
  8. confidence_validity_analysis — AUROC, calibration, quadrants

Example (4-file audit):
  python run_case_study.py \\
    --consultations day1_consultation01,day4_consultation06,day2_consultation09,day5_consultation02 \\
    --mc_mode both --align_mode graded --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ASR_metrics as metrics
import MC_confidence_alignment as mca
import MC_extraction as mce
import confidence_extraction_WP as conf_wp
import confidence_validity_analysis as cva
import run_inference_WP as infer
import whisper_logprob as wlp

DEFAULT_CONSULTATIONS = [
    "day1_consultation01",
    "day4_consultation06",
    "day2_consultation09",
    "day5_consultation02",
]

DEFAULT_PRIMOCK = ROOT / "logs" / "primock57_smoke_test" / "primock57"


def parse_modes(value: str, allowed: set[str]) -> list[str]:
    value = value.strip().lower()
    if value == "both":
        return sorted(allowed)
    if value not in allowed:
        raise SystemExit(f"invalid mode {value!r}; expected one of {sorted(allowed)|{'both'}}")
    return [value]


def discover_jobs(
    consultations: list[str] | None,
    *,
    all_flag: bool,
    primock_root: Path,
    channel: str,
) -> list[tuple[str, Path, Path]]:
    audio_dir = primock_root / "audio"
    tg_dir = primock_root / "transcripts"
    if all_flag:
        ids = sorted(
            p.stem.replace(f"_{channel}", "")
            for p in tg_dir.glob(f"*_{channel}.TextGrid")
        )
    else:
        ids = consultations or DEFAULT_CONSULTATIONS

    jobs: list[tuple[str, Path, Path]] = []
    for cid in ids:
        wav = audio_dir / f"{cid}_{channel}.wav"
        tg = tg_dir / f"{cid}_{channel}.TextGrid"
        if not tg.exists():
            print(f"[run_case_study] SKIP {cid}: missing TextGrid {tg}")
            continue
        if not wav.exists():
            print(f"[run_case_study] SKIP {cid}: missing audio {wav}")
            continue
        jobs.append((cid, wav, tg))
    if not jobs:
        raise SystemExit("no consultations found — check --primock_root / LFS audio")
    return jobs


def write_side_by_side(path: Path, rows: list[dict], modes: list[str]) -> None:
    """Pooled metrics for each mc_mode side by side."""
    by_mode = {m: None for m in modes}
    for r in rows:
        if r.get("consultation_id") == "pooled" and r.get("mc_mode") in by_mode:
            by_mode[r["mc_mode"]] = r
    fieldnames = ["metric"] + modes
    metric_keys = [
        ("n_mc_concept", "n_mc_concepts_ref"),
        ("n_mc_word", "n_mc_words_ref"),
        ("wer", "wer_pooled"),
        ("wing_mc_wer", "wing_mc_wer_pooled"),
        ("concept_mc_error_rate", "concept_mc_error_pooled"),
        ("word_mc_error_rate", "word_mc_error_pooled"),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for src, label in metric_keys:
            row = {"metric": label}
            for m in modes:
                r = by_mode.get(m) or {}
                row[m] = r.get(src, "")
            w.writerow(row)


def write_run_readme(path: Path, *, jobs: list, mc_modes: list[str], align_modes: list[str]) -> None:
    text = f"""# Whisper case-study run

Consultations: {", ".join(c for c, _, _ in jobs)}
MC modes: {", ".join(mc_modes)}
Align modes: {", ".join(align_modes)}

## Level 1 (NHS stakeholder) — start in `pooled/`
- `main_summary.csv` — WER, Wing MC-WER, concept MC error
- `results_concept_segment.json` — AUROC (main path)
- `calibration_curve_concept_segment.png` — calibration
- `quadrants_concept_segment.md` — high-conf incorrect

## Level 2 (pipeline trust) — per consultation + side-by-side
- `*/reference_tagged_{{segment|flat}}.csv` — do MCs make sense?
- `*/mc_join_table_*.csv` — is confidence on the right word?
- `*/substitution_audit_*.csv` — substitution context
- `pooled/mc_mode_side_by_side.csv` — numeric support for segment vs flat

## Level 3 (Whisper appendix)
- `pooled/arms_comparison.csv`
- `*/word_confidence.csv`, normalised transcripts
"""
    path.write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--consultations",
        default=",".join(DEFAULT_CONSULTATIONS),
        help="Comma-separated consultation IDs (ignored if --all)",
    )
    ap.add_argument("--all", action="store_true", help="Run all consultations for --channel")
    ap.add_argument("--dataset", default="primock57")
    ap.add_argument("--primock_root", type=Path, default=DEFAULT_PRIMOCK)
    ap.add_argument("--channel", choices=["patient", "doctor"], default="patient")
    ap.add_argument("--mc_mode", default="both", help="segment | flat | both")
    ap.add_argument("--align_mode", default="graded", help="graded | flat | both")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "results" / "case_study_whisper")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--vad", action="store_true", default=True)
    ap.add_argument("--no_vad", action="store_true")
    ap.add_argument("--vad_threshold", type=float, default=0.3)
    ap.add_argument("--tagger", choices=["umls", "skip"], default="umls")
    ap.add_argument("--high_conf", type=float, default=0.9)
    ap.add_argument("--low_conf", type=float, default=0.5)
    ap.add_argument("--config", type=Path, default=ROOT / "configs.yaml")
    args = ap.parse_args()

    mc_modes = parse_modes(args.mc_mode, {"segment", "flat"})
    align_modes = parse_modes(args.align_mode, {"graded", "flat"})
    use_vad = not args.no_vad
    device = infer.resolve_device(args.device)

    consultations = [c.strip() for c in args.consultations.split(",") if c.strip()]
    jobs = discover_jobs(
        None if args.all else consultations,
        all_flag=args.all,
        primock_root=args.primock_root,
        channel=args.channel,
    )

    run_dir = args.out_dir / datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    pooled_dir = run_dir / "pooled"
    pooled_dir.mkdir(parents=True, exist_ok=True)
    write_run_readme(run_dir / "README.md", jobs=jobs, mc_modes=mc_modes, align_modes=align_modes)

    d_configs = mce.load_d_configs(args.config)
    nlp = linker = None
    if args.tagger == "umls":
        nlp, linker = mce.setup_umls_tagger()

    print(f"[run_case_study] device={device} jobs={len(jobs)} out={run_dir}")
    model, whisper_ts = infer.load_whisper_model(device, cache_dir=ROOT / ".whisper_cache")
    vad_model = vad_utils = None
    if use_vad:
        import silero_vad as sv

        vad_model, vad_utils = sv.load_silero()

    all_metric_rows: list[dict] = []
    validity_payloads: dict = {}

    for cid, wav, tg in jobs:
        print(f"\n=== {cid} ===")
        cdir = run_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)

        audio_np, sr = infer.load_audio_16k(wav)
        audio_np, vad_applied, vad_note = infer.apply_vad(
            audio_np,
            sr,
            enabled=use_vad,
            threshold=args.vad_threshold,
            vad_model=vad_model,
            vad_utils=vad_utils,
        )
        if vad_note:
            print(f"  [vad] {vad_note}")

        result = infer.transcribe_raw(model, whisper_ts, audio_np)
        raw_rows, _segs, full_text = infer.result_to_hyp_rows(result)
        infer.write_raw_outputs(
            cdir,
            consultation_id=cid,
            result=result,
            hyp_rows=raw_rows,
            full_text=full_text,
            vad_applied=vad_applied,
        )

        hyp_conf = conf_wp.build_word_confidence(raw_rows, d_configs, apply_wing_norm=True)
        conf_wp.write_word_confidence(
            cdir / "word_confidence.csv",
            hyp_conf,
            headers=[f"vad_applied={vad_applied}", f"device={device}"],
        )

        # Reference normalised transcript (Wing)
        from dataset_prepare.custom_dataset import pre_process_transcript

        ref_segments = mce.reference_segments_from_textgrid(tg)
        ref_raw = " ".join(ref_segments)
        ref_norm = pre_process_transcript(ref_raw, d_configs)
        hyp_norm = " ".join(h["word"] for h in hyp_conf)
        (cdir / "transcript_reference_normalised.txt").write_text(ref_norm + "\n", encoding="utf-8")
        (cdir / "transcript_hypothesis_normalised.txt").write_text(hyp_norm + "\n", encoding="utf-8")

        base_ref_for_wer = [
            {"word": tok, "norm": wlp.normalise_word(tok)} for tok in ref_norm.split() if tok
        ]

        per_c_metrics: list[dict] = []
        for mc_mode in mc_modes:
            if nlp is None:
                print("  [MC] tagger=skip — empty medical tags")
                ref_tagged = [
                    {
                        "ref_idx": i,
                        "word": r["word"],
                        "norm": r["norm"],
                        "is_medical": False,
                        "med_term": "",
                        "CUI": "",
                        "semantic_type": "",
                    }
                    for i, r in enumerate(base_ref_for_wer)
                ]
                hyp_tagged = []
            else:
                ref_tagged = mce.tag_reference(
                    mc_mode=mc_mode,
                    textgrid_path=tg,
                    flat_text=ref_raw,
                    nlp=nlp,
                    linker=linker,
                    d_configs=d_configs,
                )
                hyp_tagged = mce.tag_hypothesis_text(
                    mc_mode=mc_mode,
                    hyp_text=hyp_norm,
                    nlp=nlp,
                    linker=linker,
                    d_configs=d_configs,
                )

            mce.write_tagged_csv(
                cdir / f"reference_tagged_{mc_mode}.csv",
                ref_tagged,
                headers=[f"mc_mode={mc_mode}"],
            )
            mce.write_tagged_csv(
                cdir / f"hypothesis_tagged_{mc_mode}.csv",
                hyp_tagged,
                headers=[f"mc_mode={mc_mode}"],
            )

            for align_mode in align_modes:
                stack = mca.run_alignment_stack(
                    cid,
                    ref_tagged,
                    hyp_conf,
                    cdir,
                    mc_mode=mc_mode,
                    align_mode=align_mode,
                    headers=[
                        f"mc_mode={mc_mode}",
                        f"align_mode={align_mode}",
                        f"vad_applied={vad_applied}",
                    ],
                )
                join_rates = metrics.join_table_mc_error_rates(
                    stack["word_join"], stack["concept_join"]
                )
                # Wing MC-WER uses flat get_medical_term_stats for comparability;
                # still report per mc_mode join Metric 1/2 from this stack.
                wer_row = metrics.compute_wer_and_mc_wer(
                    cid,
                    ref_tagged if ref_tagged else base_ref_for_wer,
                    hyp_conf,
                    ref_tagged_for_terms=ref_tagged,
                    hyp_tagged_for_terms=hyp_tagged,
                    nlp=nlp,
                    linker=linker,
                    d_configs=d_configs,
                    use_wing_extraction=(nlp is not None),
                )
                merged = metrics.merge_metrics(
                    wer_row, join_rates, mc_mode=mc_mode, align_mode=align_mode
                )
                merged["word_mc_errors"] = join_rates["word_mc_errors"]
                per_c_metrics.append(merged)
                all_metric_rows.append(merged)

        metrics.write_wer_summary(cdir / "wer_summary.csv", per_c_metrics)

    # Pooled summaries
    summary_rows: list[dict] = []
    for mc_mode in mc_modes:
        for align_mode in align_modes:
            subset = [
                r
                for r in all_metric_rows
                if r.get("mc_mode") == mc_mode and r.get("align_mode") == align_mode
            ]
            summary_rows.extend(subset)
            summary_rows.extend(metrics.pool_and_macro(subset))

    metrics.write_wer_summary(pooled_dir / "main_summary.csv", summary_rows)
    if len(mc_modes) > 1:
        write_side_by_side(
            pooled_dir / "mc_mode_side_by_side.csv",
            [r for r in summary_rows if r.get("align_mode") == align_modes[0]],
            mc_modes,
        )

    # Decomposition table
    decomp_fields = [
        "consultation_id",
        "mc_mode",
        "align_mode",
        "substitutions",
        "deletions",
        "insertions",
        "mc_substitutions",
        "mc_deletions",
        "mc_insertions",
    ]
    with (pooled_dir / "mc_wer_decomposition.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=decomp_fields, extrasaction="ignore")
        w.writeheader()
        for r in all_metric_rows:
            w.writerow({k: r.get(k, "") for k in decomp_fields})

    # Validity on pooled join tables per mc_mode (graded primary)
    for mc_mode in mc_modes:
        align_tag = align_modes[0]
        suffix = mc_mode if align_tag == "graded" else f"{mc_mode}_{align_tag}"
        concept_rows = cva.collect_rows(run_dir, f"**/mc_concept_join_table_{suffix}.csv")
        word_rows = cva.collect_rows(run_dir, f"**/mc_join_table_{suffix}.csv")
        if concept_rows:
            validity_payloads[f"concept_{suffix}"] = cva.analyse_join_rows(
                concept_rows,
                level="concept",
                out_dir=pooled_dir,
                suffix=suffix,
                high=args.high_conf,
                low=args.low_conf,
            )
        if word_rows:
            validity_payloads[f"word_{suffix}"] = cva.analyse_join_rows(
                word_rows,
                level="word",
                out_dir=pooled_dir,
                suffix=suffix,
                high=args.high_conf,
                low=args.low_conf,
            )

    # Arms comparison from concept results
    arms_src = {
        k.replace("concept_", ""): v
        for k, v in validity_payloads.items()
        if k.startswith("concept_")
    }
    if arms_src:
        # rebuild as analyse payload shape
        flat = {}
        for suf, payload in arms_src.items():
            flat[suf] = payload
        cva.write_arms_comparison_csv(pooled_dir / "arms_comparison.csv", flat)

    # Word vs concept AUROC snapshot
    wvc = []
    for mc_mode in mc_modes:
        suf = mc_mode
        c_key, w_key = f"concept_{suf}", f"word_{suf}"
        if c_key in validity_payloads and w_key in validity_payloads:
            ca = validity_payloads[c_key]["arms"].get("conf_mean", {})
            wa = validity_payloads[w_key]["arms"].get("conf_mean", {})
            wvc.append(
                {
                    "mc_mode": mc_mode,
                    "auroc_concept_conf_mean": ca.get("auroc"),
                    "auroc_word_conf_mean": wa.get("auroc"),
                    "n_concept": ca.get("n"),
                    "n_word": wa.get("n"),
                }
            )
    (pooled_dir / "word_vs_concept_conf.json").write_text(
        json.dumps(wvc, indent=2), encoding="utf-8"
    )

    # Stakeholder metrics markdown
    stakeholder = ["# Stakeholder metrics (Level 1)", ""]
    for suf, payload in validity_payloads.items():
        if not suf.startswith("concept_"):
            continue
        arm = payload.get("arms", {}).get("conf_mean", {})
        stakeholder.append(f"## {suf}")
        stakeholder.append(
            f"- AUROC(conf_mean)={arm.get('auroc')} "
            f"CI=[{arm.get('ci_low')}, {arm.get('ci_high')}] N={arm.get('n')}"
        )
        stakeholder.append(f"- Quadrants: {payload.get('quadrants')}")
        stakeholder.append("")
    (pooled_dir / "stakeholder_metrics.md").write_text(
        "\n".join(stakeholder), encoding="utf-8"
    )

    meta = {
        "run_dir": str(run_dir),
        "dataset": args.dataset,
        "consultations": [c for c, _, _ in jobs],
        "mc_modes": mc_modes,
        "align_modes": align_modes,
        "device": device,
        "vad": use_vad,
        "channel": args.channel,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[run_case_study] done → {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
