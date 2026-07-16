#!/usr/bin/env python3
"""
One-sample Wing-style MC-WER using real scispaCy + en_core_sci_lg + UMLS linker.

Outputs under logs/mc_wer_standalone/ (isolated from primock57_smoke_test).

Stock Wing calc_dataset only tags predictions; for a meaningful MC-WER on one row we
tag BOTH reference and hypothesis (second pass with column_prefix='pred_').
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import jiwer
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "logs" / "mc_wer_standalone"
DEFAULT_REF = REPO_ROOT / "logs/primock57_smoke_test/torch28/day1_consultation01_doctor_first60s_reference.txt"
DEFAULT_PRED = REPO_ROOT / "logs/primock57_smoke_test/torch28/day1_consultation01_doctor_first60s_prediction.txt"
DEFAULT_CONFIG = REPO_ROOT / "configs.yaml"


def calc_mc_wer(mc_df: pd.DataFrame) -> list[dict]:
    """Mirror calculate_metrics.calc_mc_wer (no import of calculate_metrics — avoids extra nlp load)."""

    def transform_units(text):
        if pd.isna(text) or str(text).strip() == "":
            return ""
        units = [t.strip().replace(" ", "_").lower() for t in str(text).split(",") if t.strip()]
        return " ".join(units)

    GROUPS = {
        "diseases": {"T033", "T047", "T184", "T191"},
        "medications": {"T121", "T195", "T200"},
        "procedures": {"T058", "T060", "T061"},
    }

    results = []
    for concept in ["med_terms", *GROUPS]:
        gt_col = concept
        pred_col = f"pred_{concept}"
        refs = mc_df[gt_col].apply(transform_units).tolist()
        preds = mc_df[pred_col].apply(transform_units).tolist()
        overall_wer = jiwer.wer(refs, preds)
        results.append({"Concept": concept, "Overall WER": round(overall_wer, 4)})

    return results


def calculate_metrics_row(df: pd.DataFrame) -> tuple[float, float, list[dict]]:
    preds = df["norm_pred"].tolist()
    refs = df["label"].tolist()
    refs = [str(r) if pd.notnull(r) else "" for r in refs]
    preds = [str(p) if pd.notnull(p) else "" for p in preds]
    wer_score = jiwer.wer(refs, preds)
    cer_score = jiwer.cer(refs, preds)
    mc_score = calc_mc_wer(df)
    return wer_score, cer_score, mc_score


def write_blocker(out_dir: Path, stage: str, exc: BaseException) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tb = traceback.format_exc()
    payload = {
        "ok": False,
        "stage": stage,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback_tail": tb[-8000:] if len(tb) > 8000 else tb,
    }
    (out_dir / "blocker.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "RUN_ON_LINUX.md").write_text(
        "# MC-WER standalone blocked in this environment\n\n"
        "Install and run on **Linux x86_64** or **Docker (linux/amd64)** with full "
        "`requirements.txt` (scispacy + `en_core_sci_lg` + UMLS linker + `nmslib-metabrainz`).\n\n"
        "See `logs/mc_wer_standalone/README.md` and `blocker.json` for details.\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone Wing-style MC-WER for one ref/pred pair.")
    ap.add_argument("--ref", type=Path, default=DEFAULT_REF)
    ap.add_argument("--pred", type=Path, default=DEFAULT_PRED)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import spacy  # noqa: F401
        import scispacy  # noqa: F401
        from scispacy.linking import EntityLinker  # noqa: F401
    except Exception as e:
        write_blocker(out_dir, "import_scispacy_spacy", e)
        print(f"[mc_wer_standalone] BLOCKED at scispacy/spacy import: {e}", file=sys.stderr)
        return 1

    sys.path.insert(0, str(REPO_ROOT))
    try:
        import dataset_prepare.custom_dataset as ds
    except Exception as e:
        write_blocker(out_dir, "import_custom_dataset", e)
        print(f"[mc_wer_standalone] BLOCKED at custom_dataset import: {e}", file=sys.stderr)
        return 1

    try:
        ref_raw = args.ref.read_text().strip()
        pred_raw = args.pred.read_text().strip()
        configs = ds.load_yaml(str(args.config))
        d_configs = configs.get("dataset", {})
        norm_label = ds.pre_process_transcript(ref_raw, d_configs=d_configs)
        norm_pred = ds.pre_process_transcript(pred_raw, d_configs=d_configs)

        df = pd.DataFrame(
            [
                {
                    "label": norm_label,
                    "prediction": pred_raw,
                    "norm_pred": norm_pred,
                }
            ]
        )

        nlp = spacy.load("en_core_sci_lg")
        nlp.add_pipe("scispacy_linker", config={"resolve_abbreviations": False, "linker_name": "umls"})
        linker = nlp.get_pipe("scispacy_linker")

        # Reference concepts (Wing calc_dataset only tags preds; we tag both for one-row MC-WER.)
        stats_ref, df = ds.get_medical_term_stats(
            df, nlp=nlp, linker=linker, source_column="label", column_prefix="", batch_size=4
        )
        stats_pred, df = ds.get_medical_term_stats(
            df, nlp=nlp, linker=linker, source_column="norm_pred", column_prefix="pred_", batch_size=4
        )

        wer, cer, mc = calculate_metrics_row(df)

        result = {
            "ok": True,
            "ref_path": str(args.ref.resolve()),
            "pred_path": str(args.pred.resolve()),
            "config_path": str(args.config.resolve()),
            "note": (
                "Reference and hypothesis were both passed through Wing pre_process_transcript "
                "(configs dataset section). MC-WER uses comma-joined concept strings per "
                "get_medical_term_stats + calc_mc_wer."
            ),
            "wer": float(wer),
            "cer": float(cer),
            "mc_wer": mc,
        }
        (out_dir / "mc_wer_results.json").write_text(json.dumps(result, indent=2))
        pd.DataFrame(mc).to_csv(out_dir / "mc_wer_results.csv", index=False)
        df.to_csv(out_dir / "tagged_row.csv", index=False)
        (out_dir / "stats_ref.json").write_text(json.dumps(stats_ref, indent=2, default=str))
        (out_dir / "stats_pred.json").write_text(json.dumps(stats_pred, indent=2, default=str))
        if (out_dir / "blocker.json").exists():
            (out_dir / "blocker.json").unlink()
        if (out_dir / "RUN_ON_LINUX.md").exists():
            (out_dir / "RUN_ON_LINUX.md").unlink()

        print(json.dumps(result, indent=2))
        return 0
    except Exception as e:
        write_blocker(out_dir, "runtime_mc_wer_pipeline", e)
        print(f"[mc_wer_standalone] BLOCKED at runtime: {e}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
