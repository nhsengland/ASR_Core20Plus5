#!/usr/bin/env python3
"""
Q1 integrated pipeline: audio -> Silero VAD -> whisper-timestamped (anti-hallucination
settings) -> confidence aggregation -> reference concept tagging (scispaCy UMLS or mock)
-> edit-distance alignment -> per-concept join table with confidence + correctness.

Structural template: tier1_analysis.transcribe_consultation (NOT post_vad_intervention.main).

Reused (no reimplementation):
  - decoder settings dict            (post_vad_intervention.py L409-417, here DECODER_SETTINGS)
  - monkey-patch                     (tier1_analysis.install_logprob_capture)
  - confidence aggregation           (tier1_analysis.conf_arms)
  - edit-distance alignment          (tier1_analysis.align)
  - mock concept tagger              (tier1_analysis.tag_reference_words / medical_lookup)
  - VAD filter                       (stage5_silero_vad_smoke.vad_filter_waveform / load_silero)

Out of scope (explicit TODOs handled in analyse_q1.py boundary): fairness slicing,
calibration beyond reliability, timestamp realignment.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
for _p in (ROOT, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import tier1_analysis as t1  # noqa: E402  (root pipeline helpers, reused)
import stage5_silero_vad_smoke as vad  # noqa: E402  (VAD filter, reused)

MODEL_NAME = "large-v3"
LANGUAGE = "en"
MODEL_CACHE = ROOT / ".whisper_cache"

# Anti-hallucination decoder settings (post_vad_intervention.py L409-417, verbatim values).
DECODER_SETTINGS = {
    "language": LANGUAGE,
    "verbose": False,
    "condition_on_previous_text": False,
    "no_speech_threshold": 0.6,
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "temperature": 0,
}

TIMESTAMP_CAVEAT = (
    "NOTE: word start timestamps are relative to VAD-filtered concatenated audio, "
    "not original wall-clock timeline."
)

# Locked output schemas.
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
# One row per UMLS entity mention (multi-word concepts collapse to one row).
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
WORD_FIELDS = [
    "hyp_idx",
    "word",
    "norm",
    "start",
    "n_subtokens",
    "conf_mean",
    "conf_last",
    "conf_first",
    "lib_confidence",
]
REF_FIELDS = ["ref_idx", "word", "norm", "is_medical", "med_term", "cui"]
WER_SUMMARY_FIELDS = [
    "consultation_id",
    "n_ref_words",
    "substitutions",
    "deletions",
    "insertions",
    "wer",
    "n_mc_words",
    "mc_substitutions",
    "mc_deletions",
    "mc_insertions",
    "mc_wer",
]

# Verbatim from custom_dataset.get_medical_term_stats (TUI filter).
TUI_GROUPS = {
    "diseases": {"T033", "T047", "T184", "T191"},
    "medications": {"T121", "T195", "T200"},
    "procedures": {"T058", "T060", "T061"},
}
ALLOWED_TUIS = set().union(*TUI_GROUPS.values())
LINKER_SCORE_THRESHOLD = 0.70


# --------------------------------------------------------------------------- #
# Wing normalisation (lazy import — NeMo only loaded when called)
# --------------------------------------------------------------------------- #
def _load_d_configs() -> dict:
    import yaml

    with open(ROOT / "configs.yaml") as f:
        return yaml.safe_load(f)["dataset"]


def _wing_preprocess(text: str, d_configs: dict) -> str:
    from dataset_prepare.custom_dataset import pre_process_transcript

    return pre_process_transcript(text, d_configs)


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
def resolve_device(choice: str) -> str:
    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        if not torch.cuda.is_available():
            print("[q1] WARNING: --device cuda requested but CUDA unavailable; using cpu")
            return "cpu"
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# Audio + VAD (Stage 1)
# --------------------------------------------------------------------------- #
def load_audio_16k(path: Path) -> tuple[np.ndarray, int]:
    audio_np, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1).astype(np.float32)
    if sr != 16000:
        raise RuntimeError(f"{path}: expected 16kHz audio, got {sr}")
    return audio_np.astype(np.float32), sr


def run_vad(audio_np: np.ndarray, sr: int, vad_model, utils, threshold: float):
    """Stage 1: Silero VAD filter. On None fallback, return original audio + vad_applied=False."""
    y = torch.from_numpy(audio_np.astype(np.float32))
    vad_cfg = {"threshold": threshold}
    filtered, timestamps, note = vad.vad_filter_waveform(y, vad_model, utils, sr, vad_cfg)
    if filtered is None:
        return audio_np, False, note
    return filtered.numpy().astype(np.float32), True, None


# --------------------------------------------------------------------------- #
# Transcription + confidence (Stages 2-3)
# --------------------------------------------------------------------------- #
def transcribe_with_confidence(
    model, whisper_ts, audio_np: np.ndarray
) -> tuple[list[dict], list[str]]:
    result = whisper_ts.transcribe(model, audio_np, **DECODER_SETTINGS)
    hyp_rows: list[dict] = []
    segment_lines: list[str] = []
    for seg in result.get("segments", []):
        words = seg.get("words", [])
        if words:
            line = " ".join(w.get("text", "") for w in words).strip()
        else:
            line = (seg.get("text") or "").strip()
        if line:
            segment_lines.append(line)
        for w in words:
            tlp = w.get("token_logprobs")
            cm, cl, cf = t1.conf_arms(tlp)
            hyp_rows.append(
                {
                    "hyp_idx": len(hyp_rows),
                    "word": w.get("text", ""),
                    "start": w.get("start"),
                    "n_subtokens": len(tlp) if tlp else 0,
                    "conf_mean": cm,
                    "conf_last": cl,
                    "conf_first": cf,
                    "lib_confidence": w.get("confidence"),
                }
            )
    return hyp_rows, segment_lines


def apply_wing_norm_to_hyp_rows(hyp_rows: list[dict], d_configs: dict) -> list[dict]:
    """Per-word Wing pre_process_transcript; keeps confidence on the source Whisper token."""
    out: list[dict] = []
    for row in hyp_rows:
        wing_piece = _wing_preprocess(row["word"], d_configs)
        for tok in wing_piece.split():
            if not tok:
                continue
            out.append(
                {
                    "hyp_idx": len(out),
                    "word": tok,
                    "norm": t1.normalise_word(tok),
                    "start": row["start"],
                    "n_subtokens": row["n_subtokens"],
                    "conf_mean": row["conf_mean"],
                    "conf_last": row["conf_last"],
                    "conf_first": row["conf_first"],
                    "lib_confidence": row["lib_confidence"],
                }
            )
    return out


# --------------------------------------------------------------------------- #
# Reference concept tagging (Stage 4)
# --------------------------------------------------------------------------- #
def tag_reference_mock(ref_bundle: tuple[str, str, list[str], list[tuple[int, int]], list[str]]) -> list[dict]:
    """Mock tagger on Wing-normalised reference tokens; CUI column empty."""
    _, _, words, _, _ = ref_bundle
    norms = [t1.normalise_word(w) for w in words]
    singles, multis = t1.medical_lookup()
    is_med = [False] * len(words)
    med_hit = [""] * len(words)
    for multi in multis:
        L = len(multi)
        for i in range(0, len(norms) - L + 1):
            if tuple(norms[i : i + L]) == multi:
                for j in range(i, i + L):
                    is_med[j] = True
                    med_hit[j] = " ".join(multi)
    for i, n in enumerate(norms):
        if n in singles and not is_med[i]:
            is_med[i] = True
            med_hit[i] = n
    return [
        {"ref_idx": i, "word": w, "norm": n, "is_medical": m, "med_term": t, "cui": ""}
        for i, (w, n, m, t) in enumerate(zip(words, norms, is_med, med_hit))
    ]


def _ref_words_with_offsets(
    textgrid_path: Path, d_configs: dict
) -> tuple[str, str, list[str], list[tuple[int, int]], list[str]]:
    intervals = t1.extract_textgrid_intervals(textgrid_path)
    segments = [
        t1.strip_primock_tags(seg)
        for seg in intervals
        if seg.strip() and seg.lower() not in {"sp", "sil"}
    ]
    raw_cleaned = " ".join(segments)
    wing_cleaned = _wing_preprocess(raw_cleaned, d_configs)
    words = [w for w in wing_cleaned.split() if w]
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for w in words:
        start = wing_cleaned.index(w, cursor)
        offsets.append((start, start + len(w)))
        cursor = start + len(w)
    return raw_cleaned, wing_cleaned, words, offsets, segments


def tag_reference_umls(
    ref_bundle: tuple[str, str, list[str], list[tuple[int, int]], list[str]], nlp, linker, d_configs: dict
) -> list[dict]:
    """UMLS tagger: scispaCy en_core_sci_lg + UMLS linker (segment-aware).

    NER runs per TextGrid interval with punctuation preserved; entities are mapped
    onto the fully Wing-normalised word sequence used for alignment.
    """
    from dataset_prepare.medical_ner import tag_words_from_segments

    _, _, words, _, segments = ref_bundle
    tagged_words, norms, is_med, med_hit, cui_hit = tag_words_from_segments(
        nlp,
        linker,
        segments,
        d_configs,
        score_threshold=LINKER_SCORE_THRESHOLD,
        normalise=t1.normalise_word,
    )
    # Fall back to bundle words if segment path produced nothing (empty TextGrid).
    if not tagged_words:
        tagged_words, norms, is_med, med_hit, cui_hit = words, [t1.normalise_word(w) for w in words], [False] * len(words), [""] * len(words), [""] * len(words)

    return [
        {"ref_idx": i, "word": w, "norm": n, "is_medical": m, "med_term": t, "cui": c}
        for i, (w, n, m, t, c) in enumerate(zip(tagged_words, norms, is_med, med_hit, cui_hit))
    ]


# --------------------------------------------------------------------------- #
# Alignment + join (Stages 5-6)
# --------------------------------------------------------------------------- #
def align_ref_hyp(
    ref_rows: list[dict], hyp_rows: list[dict]
) -> dict[int, tuple[str, int | None]]:
    ref_norms = [r["norm"] for r in ref_rows]
    hyp_norms = [h["norm"] for h in hyp_rows]
    return t1.align(ref_norms, hyp_norms)


def build_join_table(
    consultation_id: str,
    ref_rows: list[dict],
    hyp_rows: list[dict],
    mapping: dict[int, tuple[str, int | None]],
) -> list[dict]:
    """Word-level join: one row per medical reference word.

    Contiguous words that share the same med_term (+ CUI when present) get the
    same concept_id so they can be aggregated into concept-level confidence.
    """
    join_rows: list[dict] = []
    concept_serial = 0
    prev_key: tuple[str, str] | None = None

    for r in ref_rows:
        if not r["is_medical"]:
            continue
        term = (r.get("med_term") or "").strip().lower()
        cui = (r.get("cui") or "").strip()
        key = (term, cui)
        # New concept mention when term/CUI changes (or first medical word).
        if key != prev_key or not term:
            concept_serial += 1
            prev_key = key if term else None
        concept_id = f"{consultation_id}::c{concept_serial}"

        op, hidx = mapping.get(r["ref_idx"], ("del", None))
        if hidx is not None:
            h = hyp_rows[hidx]
            is_correct = h["norm"] == r["norm"]
            join_rows.append(
                {
                    "consultation_id": consultation_id,
                    "reference_word": r["word"],
                    "hypothesis_word": h["word"],
                    "CUI": r.get("cui", ""),
                    "is_correct": "true" if is_correct else "false",
                    "conf_mean": h["conf_mean"],
                    "conf_last": h["conf_last"],
                    "conf_first": h["conf_first"],
                    "alignment_type": op,
                    "med_term": r["med_term"],
                    "concept_id": concept_id,
                }
            )
        else:
            join_rows.append(
                {
                    "consultation_id": consultation_id,
                    "reference_word": r["word"],
                    "hypothesis_word": "",
                    "CUI": r.get("cui", ""),
                    "is_correct": "false",
                    "conf_mean": "",
                    "conf_last": "",
                    "conf_first": "",
                    "alignment_type": "del",
                    "med_term": r["med_term"],
                    "concept_id": concept_id,
                }
            )
    return join_rows


def _geo_mean_conf(values: list[float]) -> float | None:
    """Geometric mean of probabilities = exp(mean(log p)); matches word conf_mean."""
    if not values:
        return None
    # Clamp away from 0 so log is defined; empty/missing already filtered.
    logs = [math.log(max(v, 1e-12)) for v in values]
    return round(math.exp(sum(logs) / len(logs)), 6)


def build_concept_join_table(word_join_rows: list[dict]) -> list[dict]:
    """Collapse word-level join rows into one row per medical-concept mention.

    Correctness: all member words must be correct (strict) — matches the idea
    that the concept is wrong if any constituent word is wrong/deleted.

    Confidence arms (only over member words that have a hyp confidence):
      conf_mean  = geometric mean of word conf_mean  (natural multi-word extension)
      conf_min   = min word conf_mean                 (weakest-link / error-detection)
      conf_last  = geometric mean of word conf_last
      conf_first = geometric mean of word conf_first

    Deletions contribute to is_correct=false but have no confidence; if every
    member word is deleted, confidence fields are left empty (row excluded from
    AUROC, same as word-level deletions).
    """
    from collections import OrderedDict

    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for row in word_join_rows:
        cid = row.get("concept_id") or ""
        if not cid:
            # Backward compat: treat each word as its own concept.
            cid = f"{row.get('consultation_id','')}::{row.get('reference_word','')}:{len(groups)}"
        groups.setdefault(cid, []).append(row)

    out: list[dict] = []
    for concept_id, members in groups.items():
        ref_words = [m.get("reference_word", "") for m in members]
        hyp_words = [m.get("hypothesis_word", "") for m in members]
        ops = [m.get("alignment_type", "") for m in members]
        n_del = sum(1 for m in members if m.get("alignment_type") == "del" or not (m.get("hypothesis_word") or "").strip())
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


def extract_symmetric_mc_term_strings(
    ref_str: str,
    hyp_str: str,
    ref_rows: list[dict],
    hyp_rows: list[dict],
    mapping: dict[int, tuple[str, int | None]],
    *,
    tagger: str,
    nlp=None,
    linker=None,
    d_configs: dict | None = None,
) -> tuple[str, str]:
    """Build comma-joined MC term lists with the same rule on both sides.

    UMLS: Wing-faithful flat extraction via get_medical_term_stats on each full
    transcript (symmetric entity terms, comparable to Wing Table 6).
    Mock: aligned normalised words at each medical reference position (symmetric
    word tokens — mock tagger has no hypothesis-side entity extractor).
    """
    if tagger == "umls":
        import pandas as pd

        from dataset_prepare.custom_dataset import get_medical_term_stats

        if nlp is None or linker is None or d_configs is None:
            raise ValueError("UMLS MC-WER requires nlp, linker, and d_configs")
        df = pd.DataFrame([{"label": ref_str, "norm_pred": hyp_str}])
        _, df = get_medical_term_stats(
            df,
            nlp=nlp,
            linker=linker,
            source_column="label",
            column_prefix="",
            batch_size=4,
            d_configs=d_configs,
        )
        _, df = get_medical_term_stats(
            df,
            nlp=nlp,
            linker=linker,
            source_column="norm_pred",
            column_prefix="pred_",
            batch_size=4,
            d_configs=d_configs,
        )
        return str(df["med_terms"].iloc[0]), str(df["pred_med_terms"].iloc[0])

    ref_med: list[str] = []
    pred_med: list[str] = []
    for r in ref_rows:
        if not r["is_medical"]:
            continue
        ref_med.append(r["norm"])
        _, hidx = mapping.get(r["ref_idx"], ("del", None))
        if hidx is not None:
            pred_med.append(hyp_rows[hidx]["norm"])
    return ", ".join(ref_med), ", ".join(pred_med)


def compute_wer_summary(
    consultation_id: str,
    ref_rows: list[dict],
    hyp_rows: list[dict],
    mapping: dict[int, tuple[str, int | None]],
    *,
    tagger: str = "umls",
    nlp=None,
    linker=None,
    d_configs: dict | None = None,
) -> dict:
    """WER + MC-WER using Wing's calculate_metrics code paths (lazy import).

    Overall WER: jiwer.wer on full norm strings — same as calculate_metrics.calculate_metrics L85-90.
    MC-WER: calc_mc_wer on symmetric med_terms / pred_med_terms (same extraction rule on both sides).
    S/D/I counts: jiwer.process_words on the same strings Wing's jiwer.wer uses internally.
    """
    import jiwer
    import pandas as pd

    from calculate_metrics import calc_mc_wer

    ref_str = " ".join(r["norm"] for r in ref_rows)
    hyp_str = " ".join(h["norm"] for h in hyp_rows)
    # Wing calculate_metrics.calculate_metrics — WER on norm transcript strings.
    refs = [ref_str]
    preds = [hyp_str]
    wer_score = jiwer.wer(refs, preds)
    word_measures = jiwer.process_words(refs, preds)

    ref_med_str, pred_med_str = extract_symmetric_mc_term_strings(
        ref_str,
        hyp_str,
        ref_rows,
        hyp_rows,
        mapping,
        tagger=tagger,
        nlp=nlp,
        linker=linker,
        d_configs=d_configs,
    )

    if ref_med_str.strip():
        mc_df = pd.DataFrame(
            [
                {
                    "med_terms": ref_med_str,
                    "pred_med_terms": pred_med_str,
                    "diseases": "",
                    "medications": "",
                    "procedures": "",
                    "pred_diseases": "",
                    "pred_medications": "",
                    "pred_procedures": "",
                }
            ]
        )
        # Wing calculate_metrics.calc_mc_wer — symmetric entity terms on both sides.
        mc_wer = float(calc_mc_wer(mc_df)[0]["Overall WER"])

        def transform_units(text):
            if pd.isna(text) or str(text).strip() == "":
                return ""
            units = [
                t.strip().replace(" ", "_").lower()
                for t in str(text).split(",")
                if t.strip()
            ]
            return " ".join(units)

        ref_mc = transform_units(mc_df["med_terms"].iloc[0])
        pred_mc = transform_units(mc_df["pred_med_terms"].iloc[0])
        mc_measures = jiwer.process_words([ref_mc], [pred_mc])
        n_mc_words = len(ref_mc.split()) if ref_mc else 0
        mc_substitutions = mc_measures.substitutions
        mc_deletions = mc_measures.deletions
        mc_insertions = mc_measures.insertions
    else:
        mc_wer = 0.0
        n_mc_words = 0
        mc_substitutions = mc_deletions = mc_insertions = 0

    return {
        "consultation_id": consultation_id,
        "n_ref_words": word_measures.hits + word_measures.substitutions + word_measures.deletions,
        "substitutions": word_measures.substitutions,
        "deletions": word_measures.deletions,
        "insertions": word_measures.insertions,
        "wer": wer_score,
        "n_mc_words": n_mc_words,
        "mc_substitutions": mc_substitutions,
        "mc_deletions": mc_deletions,
        "mc_insertions": mc_insertions,
        "mc_wer": mc_wer,
    }


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def header_lines(tagger: str, device: str, vad_applied: bool, threshold: float) -> list[str]:
    tui_list = '["' + '","'.join(sorted(ALLOWED_TUIS)) + '"]'
    return [
        f"settings={DECODER_SETTINGS}",
        f"vad_config={{'method': 'Silero', 'mode': 'filter', 'threshold': {threshold}}}",
        f"tagger={tagger}",
        f"device={device}",
        f"vad_applied={'true' if vad_applied else 'false'}",
        f"tui_filter={tui_list}",
        f"linker_score_threshold={LINKER_SCORE_THRESHOLD}",
        'normalisation_ref=["strip_primock_tags","pre_process_transcript","normalise_word"]',
        'normalisation_hyp=["pre_process_transcript","normalise_word"]',
        "medical_concept_extraction=segment-aware (NER per TextGrid interval; punctuation kept for NER)",
        "surface_vs_norm=reference_word/hypothesis_word are Wing-normalised surface tokens; "
        "is_correct uses normalise_word(surface)",
        "concept_confidence=mc_concept_join_table.csv: geo-mean / min over member word confs; "
        "is_correct requires all member words correct",
        TIMESTAMP_CAVEAT,
    ]


def write_csv(path: Path, headers: list[str], fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        for h in headers:
            f.write(f"# {h}\n")
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def write_transcript_txt(
    path: Path,
    *,
    consultation_id: str,
    source: str,
    device: str,
    tagger_mode: str,
    vad_applied: bool,
    generated: str,
    body: str,
) -> None:
    header = "\n".join(
        [
            f"# consultation_id={consultation_id}",
            f"# source={source}",
            f"# device={device}",
            f"# tagger_mode={tagger_mode}",
            f"# vad_applied={'true' if vad_applied else 'false'}",
            f"# generated={generated}",
            "",
        ]
    )
    path.write_text(header + body.rstrip() + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #
def load_jobs(args: argparse.Namespace) -> list[tuple[str, Path, Path]]:
    if args.consultations_csv:
        jobs: list[tuple[str, Path, Path]] = []
        with open(args.consultations_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                jobs.append(
                    (
                        row["consultation_id"],
                        Path(row["audio_path"]),
                        Path(row["textgrid_path"]),
                    )
                )
        if not jobs:
            raise SystemExit(f"no rows in {args.consultations_csv}")
        return jobs
    if not (args.audio and args.textgrid):
        raise SystemExit("provide --consultations_csv, or both --audio and --textgrid")
    cid = Path(args.audio).stem
    return [(cid, args.audio, args.textgrid)]


def setup_umls_tagger():
    import spacy
    import scispacy  # noqa: F401
    from scispacy.linking import EntityLinker  # noqa: F401

    print("[q1] loading scispaCy en_core_sci_lg + UMLS linker ...")
    nlp = spacy.load("en_core_sci_lg")
    nlp.add_pipe("scispacy_linker", config={"resolve_abbreviations": False, "linker_name": "umls"})
    linker = nlp.get_pipe("scispacy_linker")
    return nlp, linker


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", type=Path, help="single-run raw audio wav (16kHz mono)")
    ap.add_argument("--textgrid", type=Path, help="single-run reference TextGrid")
    ap.add_argument(
        "--consultations_csv",
        type=Path,
        help="CSV with columns: consultation_id, audio_path, textgrid_path",
    )
    ap.add_argument("--out_dir", type=Path, default=ROOT / "results" / "q1")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--tagger", choices=["umls", "mock"], default="umls")
    ap.add_argument("--vad_threshold", type=float, default=0.3)
    args = ap.parse_args()

    device = resolve_device(args.device)
    print(f"[q1] device = {device}")

    jobs = load_jobs(args)
    run_dir = args.out_dir / datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[q1] run dir = {run_dir}")
    print(f"[q1] consultations = {len(jobs)}  tagger = {args.tagger}  vad_threshold = {args.vad_threshold}")

    nlp = linker = None
    if args.tagger == "umls":
        nlp, linker = setup_umls_tagger()

    # Monkey-patch BEFORE model use; load ASR + VAD models once.
    diag = t1.install_logprob_capture()
    import whisper_timestamped as whisper_ts

    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    print(f"[q1] loading whisper-timestamped {MODEL_NAME} on {device} ...")
    model = whisper_ts.load_model(MODEL_NAME, device=device, download_root=str(MODEL_CACHE))

    print("[q1] loading Silero VAD ...")
    vad_model, utils, _ = vad.load_silero({"threshold": args.vad_threshold})

    d_configs = _load_d_configs()

    for cid, audio_path, tg_path in jobs:
        print(f"[q1] -> {cid}")
        out_dir = run_dir / cid
        out_dir.mkdir(parents=True, exist_ok=True)

        audio_np, sr = load_audio_16k(audio_path)
        asr_audio, vad_applied, note = run_vad(audio_np, sr, vad_model, utils, args.vad_threshold)
        if note:
            print(f"   {note}")

        hyp_raw_rows, hyp_segment_lines = transcribe_with_confidence(model, whisper_ts, asr_audio)
        hyp_rows = apply_wing_norm_to_hyp_rows(hyp_raw_rows, d_configs)

        ref_bundle = _ref_words_with_offsets(tg_path, d_configs)
        ref_raw, ref_norm = ref_bundle[0], ref_bundle[1]

        if args.tagger == "umls":
            ref_rows = tag_reference_umls(ref_bundle, nlp, linker, d_configs)
        else:
            ref_rows = tag_reference_mock(ref_bundle)

        mapping = align_ref_hyp(ref_rows, hyp_rows)
        join_rows = build_join_table(cid, ref_rows, hyp_rows, mapping)
        concept_rows = build_concept_join_table(join_rows)
        wer_summary = compute_wer_summary(
            cid,
            ref_rows,
            hyp_rows,
            mapping,
            tagger=args.tagger,
            nlp=nlp,
            linker=linker,
            d_configs=d_configs,
        )

        generated = datetime.now().isoformat(timespec="seconds")
        hl = header_lines(args.tagger, device, vad_applied, args.vad_threshold)
        write_csv(out_dir / "word_confidence.csv", hl, WORD_FIELDS, hyp_rows)
        write_csv(
            out_dir / "reference_tagged.csv",
            hl,
            REF_FIELDS,
            [{**r, "is_medical": "true" if r["is_medical"] else "false"} for r in ref_rows],
        )
        write_csv(out_dir / "mc_join_table.csv", hl, JOIN_FIELDS, join_rows)
        write_csv(out_dir / "mc_concept_join_table.csv", hl, CONCEPT_JOIN_FIELDS, concept_rows)
        write_csv(out_dir / "wer_summary.csv", hl, WER_SUMMARY_FIELDS, [wer_summary])

        txt_meta = {
            "consultation_id": cid,
            "device": device,
            "tagger_mode": args.tagger,
            "vad_applied": vad_applied,
            "generated": generated,
        }
        write_transcript_txt(
            out_dir / "transcript_hypothesis_raw.txt",
            source="whisper_timestamped segments (pre-normalisation)",
            body="\n".join(hyp_segment_lines),
            **txt_meta,
        )
        write_transcript_txt(
            out_dir / "transcript_hypothesis_normalised.txt",
            source="hyp_rows norm after pre_process_transcript + normalise_word",
            body=" ".join(r["norm"] for r in hyp_rows),
            **txt_meta,
        )
        write_transcript_txt(
            out_dir / "transcript_reference_raw.txt",
            source="TextGrid after strip_primock_tags (pre Wing normalisation)",
            body=ref_raw,
            **txt_meta,
        )
        write_transcript_txt(
            out_dir / "transcript_reference_normalised.txt",
            source="reference after pre_process_transcript (UMLS input)",
            body=ref_norm,
            **txt_meta,
        )

        n_med = sum(1 for r in ref_rows if r["is_medical"])
        print(
            f"   hyp_words={len(hyp_rows)}  med_ref_words={n_med}  "
            f"join_rows={len(join_rows)}  concept_rows={len(concept_rows)}  "
            f"vad_applied={vad_applied}"
        )

    print(f"[q1] patch diag: round_confidence calls={diag['calls']} captured={diag['captured']}")
    print(f"[q1] done. run dir = {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
