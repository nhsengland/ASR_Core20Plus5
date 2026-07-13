"""Confidence validity: AUROC, calibration curve, high/low-conf quadrants."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

WORD_ARMS = ["conf_mean", "conf_last", "conf_first"]
CONCEPT_ARMS = ["conf_mean", "conf_min", "conf_last", "conf_first"]
N_BOOTSTRAP = 1000
SEED = 42


def _roc_auc_score(labels, scores):
    from sklearn.metrics import roc_auc_score

    return roc_auc_score(labels, scores)


def _mannwhitneyu(pos, neg, alternative="two-sided"):
    from scipy.stats import mannwhitneyu

    return mannwhitneyu(pos, neg, alternative=alternative)


def read_csv_skip_comments(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        body = [ln for ln in f if not ln.startswith("#")]
    return list(csv.DictReader(body))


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
        boots.append(_roc_auc_score(ls, ss))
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
    res["auroc"] = float(_roc_auc_score(labels, scores))
    lo, hi = bootstrap_ci(labels, scores)
    res["ci_low"], res["ci_high"] = lo, hi
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    try:
        u, p = _mannwhitneyu(pos, neg, alternative="two-sided")
        res["mwu_u"] = float(u)
        res["mwu_p"] = float(p)
    except ValueError:
        res["mwu_u"] = None
        res["mwu_p"] = None
    return res


def reliability_curve(
    rows: list[dict],
    out_png: Path,
    arm: str = "conf_mean",
    n_bins: int = 10,
    title: str = "MC concept confidence calibration",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="best")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def quadrant_block(
    rows: list[dict],
    *,
    arm: str = "conf_mean",
    high: float = 0.9,
    low: float = 0.5,
    context_fields: tuple[str, ...] = ("reference_words", "hypothesis_words", "med_term"),
) -> dict:
    buckets = {
        "high_conf_correct": [],
        "high_conf_incorrect": [],
        "low_conf_correct": [],
        "low_conf_incorrect": [],
    }
    for r in rows:
        v = r.get(arm, "")
        if v in ("", None):
            continue
        try:
            conf = float(v)
        except (TypeError, ValueError):
            continue
        correct = str(r.get("is_correct", "")).lower() == "true"
        if conf >= high:
            key = "high_conf_correct" if correct else "high_conf_incorrect"
        elif conf <= low:
            key = "low_conf_correct" if correct else "low_conf_incorrect"
        else:
            continue
        buckets[key].append(r)

    def _ex(rows_in: list[dict], n: int = 15) -> list[dict]:
        out = []
        for r in rows_in[:n]:
            out.append({k: r.get(k, "") for k in ("consultation_id", arm, "is_correct", *context_fields) if k in r or k == arm})
            out[-1][arm] = r.get(arm, "")
        return out

    return {
        "thresholds": {"high": high, "low": low, "arm": arm},
        "counts": {k: len(v) for k, v in buckets.items()},
        "examples_high_conf_incorrect": _ex(buckets["high_conf_incorrect"]),
        "examples_low_conf_correct": _ex(buckets["low_conf_correct"]),
    }


def write_quadrants_md(path: Path, quad: dict, title: str) -> None:
    lines = [
        f"# {title}",
        "",
        f"Thresholds: high≥{quad['thresholds']['high']}, low≤{quad['thresholds']['low']}, arm={quad['thresholds']['arm']}",
        "",
        "## Counts",
        "",
        "| quadrant | count |",
        "|----------|------:|",
    ]
    for k, v in quad["counts"].items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## Examples — high-confidence incorrect", ""]
    for ex in quad.get("examples_high_conf_incorrect") or []:
        lines.append(
            f"- **{ex.get('consultation_id','')}** | {ex.get('med_term','')} | "
            f"conf={ex.get(quad['thresholds']['arm'],'')} | "
            f"ref=`{ex.get('reference_words', ex.get('reference_word',''))}` | "
            f"hyp=`{ex.get('hypothesis_words', ex.get('hypothesis_word',''))}`"
        )
    lines += ["", "## Examples — low-confidence correct", ""]
    for ex in quad.get("examples_low_conf_correct") or []:
        lines.append(
            f"- **{ex.get('consultation_id','')}** | {ex.get('med_term','')} | "
            f"conf={ex.get(quad['thresholds']['arm'],'')} | "
            f"ref=`{ex.get('reference_words', ex.get('reference_word',''))}` | "
            f"hyp=`{ex.get('hypothesis_words', ex.get('hypothesis_word',''))}`"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyse_join_rows(
    rows: list[dict],
    *,
    level: str,
    out_dir: Path,
    suffix: str,
    title_prefix: str = "MC confidence",
    high: float = 0.9,
    low: float = 0.5,
) -> dict:
    arms = CONCEPT_ARMS if level == "concept" else WORD_ARMS
    out: dict = {
        "level": level,
        "suffix": suffix,
        "n_join_rows": len(rows),
        "n_bootstrap": N_BOOTSTRAP,
        "arms": {},
    }
    for arm in arms:
        labels, scores = arm_labels_scores(rows, arm)
        out["arms"][arm] = analyse_arm(labels, scores)

    results_path = out_dir / f"results_{level}_{suffix}.json"
    results_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    png = out_dir / f"calibration_curve_{level}_{suffix}.png"
    reliability_curve(
        rows,
        png,
        arm="conf_mean",
        title=f"{title_prefix} calibration [{level}/{suffix}]",
    )

    ctx = (
        ("reference_words", "hypothesis_words", "med_term")
        if level == "concept"
        else ("reference_word", "hypothesis_word", "med_term")
    )
    quad = quadrant_block(rows, arm="conf_mean", high=high, low=low, context_fields=ctx)
    write_quadrants_md(
        out_dir / f"quadrants_{level}_{suffix}.md",
        quad,
        title=f"High/low confidence × correctness [{level}/{suffix}]",
    )
    out["quadrants"] = quad["counts"]
    return out


def collect_rows(run_dir: Path, glob_pat: str) -> list[dict]:
    rows: list[dict] = []
    for p in sorted(run_dir.glob(glob_pat)):
        rows.extend(read_csv_skip_comments(p))
    return rows


def write_arms_comparison_csv(path: Path, results_by_suffix: dict) -> None:
    """Flatten AUROC per arm × mode for Level 3."""
    fieldnames = ["suffix", "level", "arm", "auroc", "ci_low", "ci_high", "n"]
    rows = []
    for suffix, payload in results_by_suffix.items():
        level = payload.get("level", "")
        for arm, stats in (payload.get("arms") or {}).items():
            rows.append(
                {
                    "suffix": suffix,
                    "level": level,
                    "arm": arm,
                    "auroc": stats.get("auroc"),
                    "ci_low": stats.get("ci_low"),
                    "ci_high": stats.get("ci_high"),
                    "n": stats.get("n"),
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
