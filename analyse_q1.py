#!/usr/bin/env python3
"""
Q1 analysis: discrimination of medical-concept correctness from confidence.

Default population is the **concept-level** join table
(`mc_concept_join_table.csv`): one row per UMLS entity mention, with
confidence aggregated over member words (geo-mean / min). That matches the
"medical concept confidence" framing and aligns the AUROC unit with MC-WER
(concept mentions), not individual words.

Word-level analysis remains available via
  --join_glob '**/mc_join_table.csv' --level word

For each arm:
  - AUROC
  - bootstrap 95% CI (n_bootstrap=1000)
  - Mann-Whitney U on confidence(correct) vs confidence(incorrect)

Writes results.json + reliability_curve.png into the run directory.

Explicit TODOs (NOT implemented here, by design): fairness slicing, calibration
curves beyond the single reliability diagram, timestamp realignment.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

# Concept-level adds conf_min (weakest member word); word-level has no conf_min.
WORD_ARMS = ["conf_mean", "conf_last", "conf_first"]
CONCEPT_ARMS = ["conf_mean", "conf_min", "conf_last", "conf_first"]
N_BOOTSTRAP = 1000
SEED = 42


def read_join_rows(run_dir: Path, join_glob: str) -> list[dict]:
    rows: list[dict] = []
    for p in sorted(run_dir.glob(join_glob)):
        with p.open("r", newline="", encoding="utf-8") as f:
            filtered = [ln for ln in f if not ln.startswith("#")]
        for r in csv.DictReader(filtered):
            rows.append(r)
    return rows


def read_wer_summaries(run_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for p in sorted(run_dir.glob("**/wer_summary.csv")):
        with p.open("r", newline="", encoding="utf-8") as f:
            filtered = [ln for ln in f if not ln.startswith("#")]
        for r in csv.DictReader(filtered):
            rows.append(r)
    return rows


def aggregate_wer_summary(rows: list[dict]) -> dict:
    if not rows:
        return {
            "mean_wer": None,
            "mean_mc_wer": None,
            "gap": None,
            "n_consultations": 0,
        }
    wers = [float(r["wer"]) for r in rows]
    mc_wers = [float(r["mc_wer"]) for r in rows]
    mean_wer = sum(wers) / len(wers)
    mean_mc_wer = sum(mc_wers) / len(mc_wers)
    return {
        "mean_wer": mean_wer,
        "mean_mc_wer": mean_mc_wer,
        "gap": mean_mc_wer - mean_wer,
        "n_consultations": len(rows),
    }


def arm_labels_scores(rows: list[dict], arm: str) -> tuple[np.ndarray, np.ndarray]:
    labels: list[int] = []
    scores: list[float] = []
    for r in rows:
        v = r.get(arm, "")
        if v in ("", None):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        labels.append(1 if str(r.get("is_correct", "")).lower() == "true" else 0)
        scores.append(fv)
    return np.array(labels), np.array(scores)


def bootstrap_ci(labels: np.ndarray, scores: np.ndarray) -> tuple[float | None, float | None]:
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(labels))
    boots: list[float] = []
    for _ in range(N_BOOTSTRAP):
        samp = rng.choice(idx, size=len(idx), replace=True)
        ls, ss = labels[samp], scores[samp]
        if len(set(ls.tolist())) < 2:
            continue
        boots.append(roc_auc_score(ls, ss))
    if not boots:
        return None, None
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def analyse_arm(labels: np.ndarray, scores: np.ndarray) -> dict:
    res: dict = {
        "n": int(len(labels)),
        "n_correct": int(labels.sum()) if len(labels) else 0,
        "n_incorrect": int((labels == 0).sum()) if len(labels) else 0,
    }
    if len(labels) == 0 or len(set(labels.tolist())) < 2:
        res.update(
            {
                "auroc": None,
                "ci_low": None,
                "ci_high": None,
                "mwu_u": None,
                "mwu_p": None,
                "note": "single-class or empty",
            }
        )
        return res

    res["auroc"] = float(roc_auc_score(labels, scores))
    lo, hi = bootstrap_ci(labels, scores)
    res["ci_low"], res["ci_high"] = lo, hi

    pos = scores[labels == 1]
    neg = scores[labels == 0]
    try:
        u, p = mannwhitneyu(pos, neg, alternative="two-sided")
        res["mwu_u"] = float(u)
        res["mwu_p"] = float(p)
    except ValueError:
        res["mwu_u"] = None
        res["mwu_p"] = None
    return res


def reliability_curve(
    rows: list[dict], out_png: Path, arm: str = "conf_mean", n_bins: int = 10, title_suffix: str = ""
) -> None:
    labels, scores = arm_labels_scores(rows, arm)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfectly calibrated")
    if len(labels) > 0:
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        bin_idx = np.clip(np.digitize(scores, bins) - 1, 0, n_bins - 1)
        xs: list[float] = []
        ys: list[float] = []
        for b in range(n_bins):
            mask = bin_idx == b
            if mask.sum() == 0:
                continue
            xs.append(float(scores[mask].mean()))
            ys.append(float(labels[mask].mean()))
        ax.plot(xs, ys, "o-", label=f"{arm} (N={len(labels)})")
    ax.set_xlabel("mean predicted confidence")
    ax.set_ylabel("empirical accuracy")
    ax.set_title(f"Q1 reliability curve (medical-concept confidence){title_suffix}")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", type=Path, required=True)
    ap.add_argument(
        "--level",
        choices=("concept", "word"),
        default="concept",
        help="concept (default): mc_concept_join_table.csv — one row per MC mention. "
        "word: mc_join_table.csv — one row per medical reference word.",
    )
    ap.add_argument(
        "--join_glob",
        default=None,
        help="Override join-table glob. Default depends on --level.",
    )
    ap.add_argument(
        "--out_suffix",
        default="",
        help="Suffix for results.json / reliability_curve.png so re-tag analyses "
        "don't overwrite the original run outputs (e.g. '_segment').",
    )
    args = ap.parse_args()

    run_dir: Path = args.run_dir
    if not run_dir.exists():
        raise SystemExit(f"run_dir does not exist: {run_dir}")

    if args.join_glob:
        join_glob = args.join_glob
    elif args.level == "concept":
        join_glob = "**/mc_concept_join_table.csv"
    else:
        join_glob = "**/mc_join_table.csv"

    arms = CONCEPT_ARMS if args.level == "concept" else WORD_ARMS

    rows = read_join_rows(run_dir, join_glob)
    if not rows and args.level == "concept":
        # Older runs may only have word-level tables.
        print(
            "[analyse_q1] WARNING: no mc_concept_join_table.csv found; "
            "falling back to word-level mc_join_table.csv. Re-run the pipeline "
            "to emit concept-level confidence."
        )
        join_glob = "**/mc_join_table.csv"
        arms = WORD_ARMS
        rows = read_join_rows(run_dir, join_glob)
        args.level = "word"

    wer_rows = read_wer_summaries(run_dir)
    out: dict = {
        "run_dir": str(run_dir),
        "level": args.level,
        "join_glob": join_glob,
        "n_join_rows": len(rows),
        "n_bootstrap": N_BOOTSTRAP,
        "arms": {},
        "wer_summary": aggregate_wer_summary(wer_rows),
        "confidence_definition": (
            "concept: geo-mean (conf_mean/last/first) and min (conf_min) over "
            "member word confidences; is_correct = all member words correct"
            if args.level == "concept"
            else "word: per aligned hypothesis word conf_arms; is_correct = norm match"
        ),
        "todos": [
            "fairness slicing",
            "calibration curves beyond reliability diagram",
            "timestamp realignment",
        ],
    }
    for arm in arms:
        labels, scores = arm_labels_scores(rows, arm)
        out["arms"][arm] = analyse_arm(labels, scores)

    suffix = args.out_suffix
    if args.level == "word" and not suffix:
        suffix = "_word"
    elif args.level == "concept" and not suffix:
        suffix = "_concept"

    results_path = run_dir / f"results{suffix}.json"
    results_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    png_path = run_dir / f"reliability_curve{suffix}.png"
    reliability_curve(rows, png_path, title_suffix=f" [{args.level}]")

    print(json.dumps(out, indent=2))
    print(f"[analyse_q1] wrote {results_path}")
    print(f"[analyse_q1] wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
