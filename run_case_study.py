#!/usr/bin/env python3
"""
Whisper MC-confidence case-study pipeline (clean entrypoint).

Stages:
  1. Audio + Silero VAD (optional)
  2. run_inference_WP — whisper-timestamped + logprob capture
  3. baseline transcript normalisation — pre_process_transcript (ref + hyp)
  4. confidence_extraction_WP — conf_mean / last / first
  5. MC_extraction — segment and/or flat UMLS tagging
  6. MC_confidence_alignment — graded and/or flat join + concept rollup
  7. ASR_metrics — WER, baseline MC-WER, Metric 1/2, S/D/I
  8. confidence_validity_analysis — AUROC, calibration, quadrants

Example (4-file audit):
  python run_case_study.py \\
    --consultations day1_consultation01,day4_consultation06,day2_consultation09,day5_consultation02 \\
    --mc_mode both --align_mode graded --device cuda
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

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

_CONSULTATION_RE = re.compile(r"(day\d+_consultation\d+)")


def parse_consultation_id(path: Path | str) -> str:
    m = _CONSULTATION_RE.search(str(path))
    if m:
        return m.group(1)
    return Path(path).stem


def channels_for_arg(channel: str) -> list[str]:
    if channel == "both":
        return ["patient", "doctor"]
    return [channel]


def channel_of(job_id: str, channel_arg: str) -> str:
    """Resolve a job's channel: from the job_id suffix when --channel both."""
    if channel_arg == "both":
        if job_id.endswith("_patient"):
            return "patient"
        if job_id.endswith("_doctor"):
            return "doctor"
        return ""
    return channel_arg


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
    ch_list = channels_for_arg(channel)
    if all_flag:
        ids = sorted(
            {
                p.stem.replace(f"_{ch}", "")
                for ch in ch_list
                for p in tg_dir.glob(f"*_{ch}.TextGrid")
            }
        )
    else:
        ids = consultations or DEFAULT_CONSULTATIONS

    jobs: list[tuple[str, Path, Path]] = []
    for cid in ids:
        for ch in ch_list:
            wav = audio_dir / f"{cid}_{ch}.wav"
            tg = tg_dir / f"{cid}_{ch}.TextGrid"
            job_id = f"{cid}_{ch}" if channel == "both" else cid
            if not tg.exists():
                print(f"[run_case_study] SKIP {job_id}: missing TextGrid {tg}")
                continue
            if not wav.exists():
                print(f"[run_case_study] SKIP {job_id}: missing audio {wav}")
                continue
            jobs.append((job_id, wav, tg))
    if not jobs:
        raise SystemExit("no consultations found — check --primock_root / LFS audio")
    return jobs


def discover_jobs_from_manifest(
    manifest: Path,
    consultations: list[str] | None,
    *,
    all_flag: bool,
    channel: str,
) -> list[tuple[str, Path, Path]]:
    df = pd.read_csv(manifest)
    if "channel" in df.columns and channel != "both":
        df = df[df["channel"].astype(str).str.lower() == channel]
    elif "channel" not in df.columns and channel != "both":
        suffix = f"_{channel}"
        df = df[df["audio"].astype(str).str.contains(suffix, regex=False)]

    if not all_flag and consultations:
        if "consultation_id" in df.columns:
            df = df[df["consultation_id"].isin(consultations)]
        else:
            df = df[
                df["audio"].astype(str).apply(parse_consultation_id).isin(consultations)
            ]

    jobs: list[tuple[str, Path, Path]] = []
    for _, row in df.iterrows():
        wav = Path(str(row["audio"]))
        if "textgrid" in row and pd.notna(row["textgrid"]):
            tg = Path(str(row["textgrid"]))
        elif "channel" in row and pd.notna(row["channel"]):
            ch_col = f"{str(row['channel']).lower()}_textgrid"
            if ch_col in row and pd.notna(row[ch_col]):
                tg = Path(str(row[ch_col]))
            else:
                print(f"[run_case_study] SKIP {wav}: no textgrid for channel row")
                continue
        elif channel == "patient" and "patient_textgrid" in row:
            tg = Path(str(row["patient_textgrid"]))
        elif channel == "doctor" and "doctor_textgrid" in row:
            tg = Path(str(row["doctor_textgrid"]))
        else:
            print(f"[run_case_study] SKIP {wav}: no textgrid column in manifest")
            continue

        cid = (
            str(row["consultation_id"])
            if "consultation_id" in row and pd.notna(row["consultation_id"])
            else parse_consultation_id(wav)
        )
        row_ch = (
            str(row["channel"]).lower()
            if "channel" in row and pd.notna(row["channel"])
            else channel
        )
        job_id = f"{cid}_{row_ch}" if row_ch in {"patient", "doctor"} else cid

        if not tg.exists():
            print(f"[run_case_study] SKIP {job_id}: missing TextGrid {tg}")
            continue
        if not wav.exists():
            print(f"[run_case_study] SKIP {job_id}: missing audio {wav}")
            continue
        jobs.append((job_id, wav, tg))

    if not jobs:
        raise SystemExit(f"no jobs from manifest {manifest} — check --channel / --consultations")
    return jobs


def load_configs(config_path: Path) -> dict:
    with config_path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_vad_processor(config_path: Path, *, threshold: float):
    from process_audio import AudioProcessor

    configs = copy.deepcopy(load_configs(config_path))
    ap_cfg = configs.setdefault("audio_processing", {})
    vad_cfg = ap_cfg.setdefault("vad", {})
    vad_cfg["enabled"] = True
    vad_cfg.setdefault("method", "Silero")
    vad_cfg["threshold"] = threshold
    return AudioProcessor(configs)


def write_side_by_side(path: Path, rows: list[dict], modes: list[str]) -> None:
    """Pooled metrics for each mc_mode side by side."""
    by_mode = {m: None for m in modes}
    for r in rows:
        if r.get("consultation_id") == "pooled" and r.get("mc_mode") in by_mode:
            by_mode[r["mc_mode"]] = r
    fieldnames = ["metric"] + modes
    metric_keys = [
        ("n_mc_concept", "n_mc_concepts_ref"),
        ("n_mc_concept_scored", "n_mc_concepts_scored"),
        ("wer", "wer_pooled"),
        ("mc_wer", "mc_wer_pooled"),
        ("concept_mc_error_rate", "concept_mc_error_pooled"),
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


def write_align_side_by_side(
    path: Path,
    summary_rows: list[dict],
    validity_payloads: dict,
    *,
    mc_modes: list[str],
    align_modes: list[str],
) -> None:
    """Stage B (v2 U5): graded vs flat join aligner, side by side per mc_mode."""
    pooled = {
        (r.get("mc_mode"), r.get("align_mode")): r
        for r in summary_rows
        if r.get("consultation_id") == "pooled"
    }
    combos = [(m, a) for m in mc_modes for a in align_modes]
    fieldnames = ["metric"] + [f"{m}_{a}" for m, a in combos]

    def _concept_payload(m: str, a: str) -> dict:
        suffix = m if a == "graded" else f"{m}_{a}"
        return validity_payloads.get(f"concept_{suffix}") or {}

    rows = []
    for label, getter in [
        ("n_mc_concept", lambda m, a: (pooled.get((m, a)) or {}).get("n_mc_concept", "")),
        ("n_mc_concept_scored", lambda m, a: (pooled.get((m, a)) or {}).get("n_mc_concept_scored", "")),
        ("concept_mc_error_rate", lambda m, a: (pooled.get((m, a)) or {}).get("concept_mc_error_rate", "")),
        ("auroc_concept_conf_mean", lambda m, a: (_concept_payload(m, a).get("arms", {}).get("conf_mean", {}) or {}).get("auroc", "")),
        ("high_conf_incorrect", lambda m, a: (_concept_payload(m, a).get("quadrants", {}) or {}).get("high_conf_incorrect", "")),
        ("low_conf_correct", lambda m, a: (_concept_payload(m, a).get("quadrants", {}) or {}).get("low_conf_correct", "")),
    ]:
        row = {"metric": label}
        for m, a in combos:
            row[f"{m}_{a}"] = getter(m, a)
        rows.append(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_run_readme(path: Path, *, jobs: list, mc_modes: list[str], align_modes: list[str]) -> None:
    text = f"""# Whisper case-study run

Consultations: {", ".join(c for c, _, _ in jobs)}
MC modes: {", ".join(mc_modes)}
Align modes: {", ".join(align_modes)}

## Level 1 (NHS stakeholder) — start in `pooled/`
- `main_summary.csv` — WER, baseline MC-WER, concept MC error (per-channel pooled rows too)
- `results_concept_segment.json` — AUROC + ECE (main path)
- `calibration_curve_concept_segment.png` — calibration (dot size = bin sample size)
- `calibration_bins_concept_segment.csv` — raw per-bin table behind the curve
- `quadrants_concept_segment.md` — high-conf incorrect
- `mc_entities.json` — extracted MC list per consultation (ref + hyp)
- `results_word_general_*.json` — general (all-word) confidence AUROC baseline

## Sample sizes (N)
`n_mc_concept` counts every reference concept in the join table. Concepts
fully deleted by the model have no hypothesis word and therefore no
confidence, so they cannot enter AUROC/calibration: those use
`n_mc_concept_scored` / `N_scored`. Both are reported side by side; deletions
still count as errors in the concept MC error rate.

## Level 2 (pipeline trust) — per consultation + side-by-side
- `*/reference_tagged_{{segment|flat}}.csv` — do MCs make sense?
- `*/hypothesis_tagged_segment.csv` — punctuation-aware NER on raw ASR text;
  the flat variant keeps Wing-legacy junk spans on purpose (segment-vs-flat evidence)
- `*/mc_join_table_*.csv` — is confidence on the right word?
- `*/mc_wer_terms_*.csv` — symmetric MC-WER term lists with hit/sub/del/ins ops
- `*/substitution_audit_*.csv` — substitution context
- `pooled/mc_mode_side_by_side.csv` — numeric support for segment vs flat
- `pooled/stageB_align_side_by_side.csv` — graded vs flat join aligner (when --align_mode both)
- `pooled/align_graded_vs_flat_diff.csv` — row-level graded-vs-flat attribution diff
  with ±context (when --align_mode both)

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
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="baseline processed CSV (from process_audio); skips in-memory VAD by default",
    )
    ap.add_argument("--primock_root", type=Path, default=DEFAULT_PRIMOCK)
    ap.add_argument(
        "--channel",
        choices=["patient", "doctor", "both"],
        default="patient",
        help="Audio/ref channel; both = patient + doctor jobs",
    )
    ap.add_argument("--mc_mode", default="both", help="segment | flat | both")
    ap.add_argument("--align_mode", default="graded", help="graded | flat | both")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "results" / "case_study_whisper")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument(
        "--vad",
        action="store_true",
        help="Enable in-memory Silero VAD (default on for --primock_root; off for --manifest)",
    )
    ap.add_argument("--no_vad", action="store_true", help="Disable in-memory Silero VAD")
    ap.add_argument("--vad_threshold", type=float, default=0.3)
    ap.add_argument("--tagger", choices=["umls", "skip"], default="umls")
    ap.add_argument("--high_conf", type=float, default=0.9)
    ap.add_argument("--low_conf", type=float, default=0.5)
    ap.add_argument(
        "--headline_arm",
        choices=["conf_mean", "conf_last", "conf_first", "conf_min"],
        default="conf_mean",
        help="Confidence arm used for calibration curve + quadrants",
    )
    ap.add_argument(
        "--calibration_bins",
        choices=["equalwidth", "quantile"],
        default="equalwidth",
        help="Calibration binning: equalwidth (fixed 0-1) or quantile (equal-count)",
    )
    ap.add_argument("--config", type=Path, default=ROOT / "configs.yaml")
    args = ap.parse_args()

    mc_modes = parse_modes(args.mc_mode, {"segment", "flat"})
    align_modes = parse_modes(args.align_mode, {"graded", "flat"})
    use_manifest = args.manifest is not None
    if args.no_vad:
        use_vad = False
    elif args.vad:
        use_vad = True
    elif use_manifest:
        use_vad = False
    else:
        use_vad = True
    device = infer.resolve_device(args.device)

    consultations = [c.strip() for c in args.consultations.split(",") if c.strip()]
    if use_manifest:
        jobs = discover_jobs_from_manifest(
            args.manifest,
            None if args.all else consultations,
            all_flag=args.all,
            channel=args.channel,
        )
    else:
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

    print(f"[run_case_study] device={device} jobs={len(jobs)} vad={use_vad} out={run_dir}")
    model, whisper_ts = infer.load_whisper_model(device, cache_dir=ROOT / ".whisper_cache")
    audio_processor = None
    if use_vad:
        audio_processor = build_vad_processor(args.config, threshold=args.vad_threshold)

    all_metric_rows: list[dict] = []
    validity_payloads: dict = {}
    mc_entities: dict = {}

    for cid, wav, tg in jobs:
        print(f"\n=== {cid} ===")
        cid_channel = channel_of(cid, args.channel)
        cdir = run_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)

        audio_np, sr = infer.load_audio_16k(wav)
        audio_np, vad_applied, vad_note = infer.apply_vad(
            audio_np,
            sr,
            enabled=use_vad,
            threshold=args.vad_threshold,
            processor=audio_processor,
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

        hyp_conf = conf_wp.build_word_confidence(raw_rows, d_configs, apply_baseline_norm=True)
        conf_wp.write_word_confidence(
            cdir / "word_confidence.csv",
            hyp_conf,
            headers=[f"vad_applied={vad_applied}", f"device={device}"],
        )

        # Reference normalised transcript (baseline pre_process_transcript)
        from dataset_prepare.custom_dataset import pre_process_transcript

        ref_segments = mce.reference_segments_from_textgrid(tg)
        ref_raw = " ".join(ref_segments)
        ref_norm = pre_process_transcript(ref_raw, d_configs)
        hyp_norm = " ".join(h["word"] for h in hyp_conf)
        (cdir / "transcript_reference_normalised.txt").write_text(ref_norm + "\n", encoding="utf-8")
        (cdir / "transcript_hypothesis_normalised.txt").write_text(hyp_norm + "\n", encoding="utf-8")

        base_ref_for_wer = [
            {
                "ref_idx": i,
                "word": tok,
                "norm": wlp.normalise_word(tok),
                "is_medical": False,
                "med_term": "",
                "CUI": "",
                "semantic_type": "",
            }
            for i, tok in enumerate(t for t in ref_norm.split() if t)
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
                # v2 U3: hypothesis NER gets the RAW punctuated Whisper text so
                # segment mode can sentence-split (hyp_norm has no punctuation).
                hyp_tagged = mce.tag_hypothesis_text(
                    mc_mode=mc_mode,
                    hyp_text=full_text,
                    nlp=nlp,
                    linker=linker,
                    d_configs=d_configs,
                )

            hyp_seq_match = [r["norm"] for r in hyp_tagged] == [
                h["norm"] for h in hyp_conf
            ]
            if hyp_tagged and not hyp_seq_match:
                print(
                    f"  [MC] WARNING {cid} mc_mode={mc_mode}: hypothesis_tagged norm "
                    f"sequence ({len(hyp_tagged)} words) != word_confidence sequence "
                    f"({len(hyp_conf)} words) — term lists/audit only, join unaffected"
                )

            mce.write_tagged_csv(
                cdir / f"reference_tagged_{mc_mode}.csv",
                ref_tagged,
                headers=[f"mc_mode={mc_mode}"],
            )
            mce.write_tagged_csv(
                cdir / f"hypothesis_tagged_{mc_mode}.csv",
                hyp_tagged,
                headers=[
                    f"mc_mode={mc_mode}",
                    f"norm_sequence_matches_word_confidence={hyp_seq_match}",
                ],
            )

            # MC-list snapshot per consultation × mc_mode (ref + hyp terms + counts).
            ref_counts = mce.count_mc_entities(ref_tagged)
            hyp_counts = mce.count_mc_entities(hyp_tagged) if hyp_tagged else {"n_mc_words": 0, "n_mc_concepts": 0}
            mc_entities.setdefault(cid, {})[mc_mode] = {
                "channel": cid_channel,
                "n_mc_words_ref": ref_counts["n_mc_words"],
                "n_mc_concepts_ref": ref_counts["n_mc_concepts"],
                "n_mc_words_hyp": hyp_counts["n_mc_words"],
                "n_mc_concepts_hyp": hyp_counts["n_mc_concepts"],
                "ref_terms": [t for t in metrics.unique_med_terms_from_tagged(ref_tagged).split(", ") if t],
                "hyp_terms": [t for t in metrics.unique_med_terms_from_tagged(hyp_tagged).split(", ") if t] if hyp_tagged else [],
            }

            # baseline MC-WER uses flat get_medical_term_stats for comparability
            # and does not depend on align_mode — compute once per mc_mode.
            wer_row = metrics.compute_wer_and_mc_wer(
                cid,
                ref_tagged if ref_tagged else base_ref_for_wer,
                hyp_conf,
                ref_tagged_for_terms=ref_tagged,
                hyp_tagged_for_terms=hyp_tagged,
                nlp=nlp,
                linker=linker,
                d_configs=d_configs,
                umls_extraction=(nlp is not None),
            )
            mc_term_alignment = wer_row.pop("mc_term_alignment", [])
            metrics.write_mc_wer_terms(
                cdir / f"mc_wer_terms_{mc_mode}.csv",
                mc_term_alignment,
                headers=[
                    f"mc_mode={mc_mode}",
                    "symmetric MC-WER term lists; op in hit|sub|del|ins",
                ],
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
                merged = metrics.merge_metrics(
                    wer_row,
                    join_rates,
                    mc_mode=mc_mode,
                    align_mode=align_mode,
                    channel=cid_channel,
                )
                per_c_metrics.append(merged)
                all_metric_rows.append(merged)

        # General (all-word) confidence baseline: one join per align_mode over
        # every reference word (not just MC words) so MC-confidence AUROC can be
        # compared against confidence validity across the whole transcript.
        for align_mode in align_modes:
            gen_join, _ = mca.build_word_join(
                cid, base_ref_for_wer, hyp_conf, align_mode=align_mode, medical_only=False
            )
            gsuffix = align_mode if align_mode == "graded" else f"{align_mode}"
            mca.write_csv(
                cdir / f"word_join_general_{gsuffix}.csv",
                mca.JOIN_FIELDS,
                gen_join,
                [f"align_mode={align_mode}", "general all-word confidence baseline"],
            )

        # Row-level graded-vs-flat attribution diff (±context), when both aligners run.
        if len(align_modes) > 1 and ref_tagged:
            diff_rows = mca.build_align_diff(cid, ref_tagged, hyp_conf, window=8)
            mca.write_csv(
                cdir / "align_graded_vs_flat_diff.csv",
                mca.ALIGN_DIFF_FIELDS,
                diff_rows,
                ["graded vs flat aligner disagreements; ±8 word context"],
            )

        metrics.write_wer_summary(cdir / "wer_summary.csv", per_c_metrics)

    # Pooled summaries
    channels_present = sorted({r.get("channel", "") for r in all_metric_rows if r.get("channel")})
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
            # Per-channel pooled rows (robustness axis) when >1 channel present.
            if len(channels_present) > 1:
                for ch in channels_present:
                    summary_rows.extend(
                        metrics.pool_and_macro(
                            subset,
                            channel_filter=ch,
                            pooled_label=f"pooled_{ch}",
                            macro_label=f"macro_mean_{ch}",
                        )
                    )

    metrics.write_wer_summary(pooled_dir / "main_summary.csv", summary_rows)
    if len(mc_modes) > 1:
        # Stage A holds align=graded when available (v2 U5).
        stage_a_align = "graded" if "graded" in align_modes else align_modes[0]
        write_side_by_side(
            pooled_dir / "mc_mode_side_by_side.csv",
            [r for r in summary_rows if r.get("align_mode") == stage_a_align],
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

    # Validity on pooled join tables per (mc_mode x align_mode) — v2 U5:
    # previously only align_modes[0] was analysed, which silently skipped
    # graded when --align_mode both (parse_modes sorts to [flat, graded]).
    for mc_mode in mc_modes:
        for align_mode in align_modes:
            suffix = mc_mode if align_mode == "graded" else f"{mc_mode}_{align_mode}"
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
                    headline_arm=args.headline_arm,
                    calibration_strategy=args.calibration_bins,
                )
            if word_rows:
                validity_payloads[f"word_{suffix}"] = cva.analyse_join_rows(
                    word_rows,
                    level="word",
                    out_dir=pooled_dir,
                    suffix=suffix,
                    high=args.high_conf,
                    low=args.low_conf,
                    headline_arm=args.headline_arm,
                    calibration_strategy=args.calibration_bins,
                )

    # General (all-word) confidence baseline validity, per align_mode.
    for align_mode in align_modes:
        gsuffix = align_mode if align_mode == "graded" else f"{align_mode}"
        gen_rows = cva.collect_rows(run_dir, f"**/word_join_general_{gsuffix}.csv")
        if gen_rows:
            validity_payloads[f"word_general_{gsuffix}"] = cva.analyse_join_rows(
                gen_rows,
                level="word",
                out_dir=pooled_dir,
                suffix=f"general_{gsuffix}",
                title_prefix="General (all-word) confidence",
                high=args.high_conf,
                low=args.low_conf,
                headline_arm=args.headline_arm,
                calibration_strategy=args.calibration_bins,
            )

    # MC entity list snapshot (extracted concepts per consultation).
    (pooled_dir / "mc_entities.json").write_text(
        json.dumps(mc_entities, indent=2), encoding="utf-8"
    )

    # Stage B: graded vs flat align side-by-side (per mc_mode)
    if len(align_modes) > 1:
        write_align_side_by_side(
            pooled_dir / "stageB_align_side_by_side.csv",
            summary_rows,
            validity_payloads,
            mc_modes=mc_modes,
            align_modes=align_modes,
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
        harm = payload.get("headline_arm", "conf_mean")
        arm = payload.get("arms", {}).get(harm, {})
        stakeholder.append(f"## {suf}")
        stakeholder.append(
            f"- AUROC({harm})={arm.get('auroc')} "
            f"CI=[{arm.get('ci_low')}, {arm.get('ci_high')}] "
            f"N_scored={payload.get('n_scored')} of N_total={payload.get('n_total')} "
            f"({payload.get('n_excluded_no_conf')} deletions carry no confidence)"
        )
        stakeholder.append(
            f"- Calibration: ECE={payload.get('ece')} "
            f"(strategy={payload.get('calibration_strategy')})"
        )
        stakeholder.append(f"- Quadrants: {payload.get('quadrants')}")
        stakeholder.append("")

    # General (all-word) confidence baseline for comparison against MC AUROC.
    gen_keys = sorted(k for k in validity_payloads if k.startswith("word_general_"))
    if gen_keys:
        stakeholder.append("## General (all-word) confidence baseline")
        for k in gen_keys:
            payload = validity_payloads[k]
            harm = payload.get("headline_arm", "conf_mean")
            arm = payload.get("arms", {}).get(harm, {})
            stakeholder.append(
                f"- {k}: AUROC({harm})={arm.get('auroc')} "
                f"ECE={payload.get('ece')} N_scored={payload.get('n_scored')}"
            )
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
        "headline_arm": args.headline_arm,
        "calibration_bins": args.calibration_bins,
        "manifest": str(args.manifest) if args.manifest else None,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[run_case_study] done → {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
