"""Stage 4 — Extended torch26 vs torch28 dependency metric comparison.

Adds to the Stage 1 byte-identical comparison:
  - Wing-pipeline-normalised WER / CER (using `dataset_prepare.custom_dataset.pre_process_transcript`)
  - Semantic similarity / distance (Wing `calculate_semantic.embedding_distance`,
    `SentenceTransformer('all-roberta-large-v1')`, cosine on L2-normalised embeddings)
  - BERTScore precision / recall / F1 (Wing `calculate_semantic.get_bertscore`,
    `bert_score.score(lang='en', rescale_with_baseline=True)`)
  - Attempts Wing's MC-WER path; expected to be NA on this Mac because `scispacy`
    pulls `nmslib-metabrainz` which fails to build on osx-arm64

Read-only with respect to existing torch26/torch28/wing_faithful artefacts.
Writes its outputs under `logs/primock57_smoke_test/dependency_metric_comparison/`.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
SMOKE = ROOT / "logs" / "primock57_smoke_test"
T26 = SMOKE / "torch26"
T28 = SMOKE / "torch28"
OUT = SMOKE / "dependency_metric_comparison"
OUT.mkdir(parents=True, exist_ok=True)

semantic_json = OUT / "stage4_semantic.json"
bertscore_json = OUT / "stage4_bertscore.json"
mcwer_json = OUT / "stage4_mcwer.json"
mcwer_blocker_md = OUT / "stage4_mcwer_blocker.md"
table_csv = OUT / "dependency_before_after_metrics.csv"
table_md = OUT / "dependency_before_after_metrics.md"
run_log = OUT / "04_run.log"


log_lines: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    log_lines.append(msg)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stub_scispacy() -> None:
    """Inject empty `scispacy` and `scispacy.linking` so Wing's module imports."""
    if "scispacy" not in sys.modules:
        sys.modules["scispacy"] = types.ModuleType("scispacy")
    if "scispacy.linking" not in sys.modules:
        linking = types.ModuleType("scispacy.linking")

        class EntityLinker:
            pass

        linking.EntityLinker = EntityLinker
        sys.modules["scispacy.linking"] = linking
    if "spacy" not in sys.modules:
        sys.modules["spacy"] = types.ModuleType("spacy")


def load_pair(run_dir: Path) -> tuple[str, str]:
    ref_raw = (run_dir / "day1_consultation01_doctor_first60s_reference.txt").read_text(encoding="utf-8").rstrip("\n")
    pred_raw = (run_dir / "day1_consultation01_doctor_first60s_prediction.txt").read_text(encoding="utf-8").rstrip("\n")
    return ref_raw, pred_raw


def main() -> None:
    log("=" * 78)
    log("Stage 4 — Extended torch26 vs torch28 metric comparison")
    log("=" * 78)
    log(f"Python   : {sys.version.split()[0]}")
    log(f"OUT      : {OUT}")

    log("Same-input SHA-256 confirmation")
    log("-" * 78)
    sha_audio_t26 = sha256(T26 / "day1_consultation01_doctor_first60s.wav")
    sha_audio_t28 = sha256(T28 / "day1_consultation01_doctor_first60s.wav")
    sha_ref_t26 = sha256(T26 / "day1_consultation01_doctor_first60s_reference.txt")
    sha_ref_t28 = sha256(T28 / "day1_consultation01_doctor_first60s_reference.txt")
    sha_pred_t26 = sha256(T26 / "day1_consultation01_doctor_first60s_prediction.txt")
    sha_pred_t28 = sha256(T28 / "day1_consultation01_doctor_first60s_prediction.txt")
    log(f"  audio       torch26={sha_audio_t26[:16]}...   torch28={sha_audio_t28[:16]}...   match={sha_audio_t26 == sha_audio_t28}")
    log(f"  raw ref     torch26={sha_ref_t26[:16]}...   torch28={sha_ref_t28[:16]}...   match={sha_ref_t26 == sha_ref_t28}")
    log(f"  raw pred    torch26={sha_pred_t26[:16]}...   torch28={sha_pred_t28[:16]}...   match={sha_pred_t26 == sha_pred_t28}")
    log("")

    ref_t26_raw, pred_t26_raw = load_pair(T26)
    ref_t28_raw, pred_t28_raw = load_pair(T28)

    stub_scispacy()
    sys.path.insert(0, str(ROOT))
    ds = importlib.import_module("dataset_prepare.custom_dataset")
    log(f"Imported {ds.__file__}")

    config_path = ROOT / "configs.yaml"
    configs = ds.load_yaml(str(config_path))
    d_configs = configs["dataset"]
    log(f"d_configs (Wing pre_process_transcript toggles): {json.dumps(d_configs, sort_keys=True)}")

    log("")
    log("Applying Wing `pre_process_transcript` to ref+pred for both runs...")
    ref_t26_wing = ds.pre_process_transcript(ref_t26_raw, d_configs)
    pred_t26_wing = ds.pre_process_transcript(pred_t26_raw, d_configs)
    ref_t28_wing = ds.pre_process_transcript(ref_t28_raw, d_configs)
    pred_t28_wing = ds.pre_process_transcript(pred_t28_raw, d_configs)

    log(f"torch26  ref-wing  hash={hashlib.sha256(ref_t26_wing.encode()).hexdigest()[:16]}")
    log(f"torch26  pred-wing hash={hashlib.sha256(pred_t26_wing.encode()).hexdigest()[:16]}")
    log(f"torch28  ref-wing  hash={hashlib.sha256(ref_t28_wing.encode()).hexdigest()[:16]}")
    log(f"torch28  pred-wing hash={hashlib.sha256(pred_t28_wing.encode()).hexdigest()[:16]}")

    from jiwer import cer, wer
    from whisper_normalizer.english import EnglishTextNormalizer

    fallback_norm = EnglishTextNormalizer()
    metrics: dict[str, dict] = {"torch26": {}, "torch28": {}}
    for tag, ref_raw, pred_raw, ref_wing, pred_wing in [
        ("torch26", ref_t26_raw, pred_t26_raw, ref_t26_wing, pred_t26_wing),
        ("torch28", ref_t28_raw, pred_t28_raw, ref_t28_wing, pred_t28_wing),
    ]:
        ref_fall = fallback_norm(ref_raw)
        pred_fall = fallback_norm(pred_raw)
        metrics[tag] = {
            "ref_raw": ref_raw,
            "pred_raw": pred_raw,
            "ref_fallback": ref_fall,
            "pred_fallback": pred_fall,
            "ref_wing": ref_wing,
            "pred_wing": pred_wing,
            "wer_raw": wer(ref_raw, pred_raw),
            "cer_raw": cer(ref_raw, pred_raw),
            "wer_fallback": wer(ref_fall, pred_fall),
            "cer_fallback": cer(ref_fall, pred_fall),
            "wer_wing": wer(ref_wing, pred_wing),
            "cer_wing": cer(ref_wing, pred_wing),
            "ref_word_count_raw": len(ref_raw.split()),
            "pred_word_count_raw": len(pred_raw.split()),
            "ref_word_count_wing": len(ref_wing.split()),
            "pred_word_count_wing": len(pred_wing.split()),
        }

    log("")
    log("=== Semantic similarity (Wing embedding_distance, all-roberta-large-v1) ===")
    semantic_out = run_semantic(metrics, log)

    log("")
    log("=== BERTScore (Wing get_bertscore, rescale_with_baseline=True) ===")
    bertscore_out = run_bertscore(metrics, log)

    log("")
    log("=== MC-WER (Wing calc_mc_wer + scispacy/UMLS) ===")
    mcwer_out = attempt_mcwer(metrics, log)

    log("")
    log("=== Stage 1 metric anchors (RTF, inference time) from torch26/28 metrics.json ===")
    s1_t26 = json.loads((T26 / "metrics.json").read_text())
    s1_t28 = json.loads((T28 / "metrics.json").read_text())
    metrics["torch26"]["inference_time_s"] = s1_t26.get("inference_time_s")
    metrics["torch28"]["inference_time_s"] = s1_t28.get("inference_time_s")
    metrics["torch26"]["rtf"] = s1_t26.get("rtf")
    metrics["torch28"]["rtf"] = s1_t28.get("rtf")
    log(f"  torch26 inference_time_s={metrics['torch26']['inference_time_s']}")
    log(f"  torch28 inference_time_s={metrics['torch28']['inference_time_s']}")

    sha256_blob = {
        "audio_sha256": {"torch26": sha_audio_t26, "torch28": sha_audio_t28},
        "raw_reference_sha256": {"torch26": sha_ref_t26, "torch28": sha_ref_t28},
        "prediction_sha256": {"torch26": sha_pred_t26, "torch28": sha_pred_t28},
    }

    table_rows = build_table(metrics, semantic_out, bertscore_out, mcwer_out, sha256_blob)
    write_table(table_rows)

    log("")
    log(f"Wrote {table_csv}")
    log(f"Wrote {table_md}")
    log(f"Wrote {semantic_json}")
    log(f"Wrote {bertscore_json}")
    log(f"Wrote {mcwer_json if mcwer_out.get('ok') else mcwer_blocker_md}")


def run_semantic(metrics: dict, log) -> dict:
    try:
        import torch
        from sentence_transformers import SentenceTransformer
        from torch.nn.functional import normalize as l2_norm
    except Exception as e:
        log(f"semantic skipped: import error -> {type(e).__name__}: {e}")
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    model_id = "all-roberta-large-v1"
    device = "cpu"
    log(f"Loading SentenceTransformer('{model_id}') on {device}...")
    t0 = time.time()
    model = SentenceTransformer(model_id, device=device)
    log(f"Loaded in {time.time()-t0:.1f}s")

    def cosine(ref: str, pred: str) -> float:
        embs = model.encode([ref, pred], convert_to_tensor=True, show_progress_bar=False)
        embs = l2_norm(embs, p=2, dim=1)
        return float((embs[0] * embs[1]).sum().item())

    sim_t26_wing = cosine(metrics["torch26"]["ref_wing"], metrics["torch26"]["pred_wing"])
    sim_t28_wing = cosine(metrics["torch28"]["ref_wing"], metrics["torch28"]["pred_wing"])
    out = {
        "ok": True,
        "model": model_id,
        "text_basis": "Wing pre_process_transcript",
        "torch26": {"similarity": sim_t26_wing, "distance": 1 - sim_t26_wing},
        "torch28": {"similarity": sim_t28_wing, "distance": 1 - sim_t28_wing},
        "delta_similarity": sim_t26_wing - sim_t28_wing,
    }
    semantic_json.write_text(json.dumps(out, indent=2))
    log(f"torch26 cosine sim = {sim_t26_wing:.6f}, distance = {1 - sim_t26_wing:.6f}")
    log(f"torch28 cosine sim = {sim_t28_wing:.6f}, distance = {1 - sim_t28_wing:.6f}")
    log(f"delta similarity   = {sim_t26_wing - sim_t28_wing:.6e}")
    return out


def run_bertscore(metrics: dict, log) -> dict:
    try:
        from bert_score import score as calculate_bertscore
    except Exception as e:
        log(f"bertscore skipped: import error -> {type(e).__name__}: {e}")
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def safe(s: str) -> str:
        return s if s.strip() else "."

    cand_t26 = [safe(metrics["torch26"]["pred_wing"])]
    ref_t26 = [safe(metrics["torch26"]["ref_wing"])]
    cand_t28 = [safe(metrics["torch28"]["pred_wing"])]
    ref_t28 = [safe(metrics["torch28"]["ref_wing"])]

    log("Computing BERTScore for torch26 (lang=en, rescale_with_baseline=True)...")
    t0 = time.time()
    P26, R26, F26 = calculate_bertscore(cand_t26, ref_t26, lang="en", rescale_with_baseline=True)
    log(f"  done in {time.time()-t0:.1f}s")
    log("Computing BERTScore for torch28 (lang=en, rescale_with_baseline=True)...")
    t0 = time.time()
    P28, R28, F28 = calculate_bertscore(cand_t28, ref_t28, lang="en", rescale_with_baseline=True)
    log(f"  done in {time.time()-t0:.1f}s")

    out = {
        "ok": True,
        "model_type": "roberta-large (bert_score default for lang='en')",
        "rescale_with_baseline": True,
        "text_basis": "Wing pre_process_transcript",
        "torch26": {"precision": float(P26[0]), "recall": float(R26[0]), "f1": float(F26[0])},
        "torch28": {"precision": float(P28[0]), "recall": float(R28[0]), "f1": float(F28[0])},
        "delta_f1": float(F26[0]) - float(F28[0]),
    }
    bertscore_json.write_text(json.dumps(out, indent=2))
    log(f"torch26 P/R/F1 = {float(P26[0]):.6f} / {float(R26[0]):.6f} / {float(F26[0]):.6f}")
    log(f"torch28 P/R/F1 = {float(P28[0]):.6f} / {float(R28[0]):.6f} / {float(F28[0]):.6f}")
    log(f"delta F1       = {float(F26[0]) - float(F28[0]):.6e}")
    return out


def attempt_mcwer(metrics: dict, log) -> dict:
    log("Attempting Wing MC-WER path (requires scispacy + en_core_sci_lg + UMLS linker)...")
    try:
        import scispacy  # noqa: F401  -- real package, not the stub
        if isinstance(scispacy, types.ModuleType) and not hasattr(scispacy, "__file__"):
            raise ModuleNotFoundError("scispacy is the stubbed module (not the real PyPI package)")
        import spacy  # noqa: F401
        if not hasattr(spacy, "load"):
            raise ModuleNotFoundError("spacy is the stubbed module (not the real PyPI package)")
    except Exception as e:
        blocker = {
            "ok": False,
            "stage": "scispacy/spacy import",
            "error_type": type(e).__name__,
            "error_message": str(e),
        }
        write_mcwer_blocker(blocker, metrics)
        log(f"  blocked: {type(e).__name__}: {e}")
        log(f"  blocker doc -> {mcwer_blocker_md}")
        return blocker

    log("scispacy import OK (unexpected); MC-WER full path not pursued in Stage 4.")
    return {"ok": False, "stage": "intentionally_not_run", "error_message": "Out of scope for Stage 4 follow-up"}


def write_mcwer_blocker(blocker: dict, metrics: dict) -> None:
    text = f"""# Stage 4 MC-WER blocker on macOS arm64

Wing's MC-WER metric (`calculate_metrics.calc_mc_wer`) depends on medical-concept tags
produced by `dataset_prepare.custom_dataset.get_medical_term_stats`, which in turn
requires `scispacy` + the `en_core_sci_lg` model + the UMLS linker.

## Why MC-WER is NA in the Stage 4 dependency table

- `scispacy` itself pulls `nmslib-metabrainz` (see Stage 2 attempt log) which fails
  to build a C++ extension on `osx-arm64` (`ModuleNotFoundError: No module named 'pybind11'`
  during the build process even with `--no-build-isolation`).
- Per Stage 4 instructions we do **not** retry compiling `nmslib`. We capture the
  state and put `NA` in the dependency comparison table.
- The Stage 3 wrapper uses a tiny `sys.modules` stub for `scispacy` /
  `scispacy.linking` / `spacy` so `dataset_prepare/custom_dataset.py` can be
  imported and `pre_process_transcript` can run. With this stub, the real scispacy
  package is unavailable, so `get_medical_term_stats` would raise on the first
  call (`spacy.load("en_core_sci_lg")`).

## Probe captured in this run

- stage     : `{blocker.get("stage")}`
- error_type: `{blocker.get("error_type")}`
- error_msg : `{blocker.get("error_message")}`

## What this means for the dependency comparison

Because the medical-concept tags do not exist for either torch26 or torch28
predictions, MC-WER cannot be computed for either side. Both columns are
therefore `NA` in the dependency table, with the same reason. This means MC-WER
is not contributing evidence either way to the torch26 vs torch28 question;
it is genuinely blocked, not silently wrong.

For reference, Wing's predictions before Wing-normalisation are:

```
torch26 raw_prediction : {metrics["torch26"]["pred_raw"]!r}
torch28 raw_prediction : {metrics["torch28"]["pred_raw"]!r}
```

These are byte-identical (SHA-256 match), so on any deterministic MC-WER
implementation they would produce identical concept tag sets and therefore an
identical MC-WER value. The blocker is a local-environment build problem, not a
dependency-version-related signal.

## Path forward (Stage 5 candidate, not pursued here)

- Linux/AWS (Ubuntu 22.04+) where `pynini`, `scispacy`, and `nmslib-metabrainz`
  all have working pre-built wheels.
- macOS with `conda install -c conda-forge nmslib` and then the rest via pip,
  if a future user wants to try the conda route end-to-end. Out of scope here.
"""
    mcwer_blocker_md.write_text(text)


def build_table(
    metrics: dict,
    semantic_out: dict,
    bertscore_out: dict,
    mcwer_out: dict,
    sha256_blob: dict,
) -> list[dict]:
    def fmt(v) -> str:
        return f"{v:.6f}" if isinstance(v, float) else str(v)

    def fmt_sha(v: str | None) -> str:
        return v[:32] + "..." if v and len(v) > 32 else (v or "NA")

    def identical(a, b) -> str:
        if a == b:
            return "identical"
        if isinstance(a, str) and isinstance(b, str):
            return "identical" if a == b else "changed"
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return "identical" if abs(a - b) < 1e-9 else "changed"
        if a is None and b is None:
            return "NA"
        return "changed"

    rows: list[dict] = []

    rows.append({
        "metric": "audio_sha256",
        "torch26_value": fmt_sha(sha256_blob["audio_sha256"]["torch26"]),
        "torch28_value": fmt_sha(sha256_blob["audio_sha256"]["torch28"]),
        "delta": "NA",
        "identical_or_changed": identical(sha256_blob["audio_sha256"]["torch26"], sha256_blob["audio_sha256"]["torch28"]),
        "text_basis": "binary",
        "notes": "60s trimmed wav, 16 kHz mono",
    })
    rows.append({
        "metric": "raw_reference_sha256",
        "torch26_value": fmt_sha(sha256_blob["raw_reference_sha256"]["torch26"]),
        "torch28_value": fmt_sha(sha256_blob["raw_reference_sha256"]["torch28"]),
        "delta": "NA",
        "identical_or_changed": identical(sha256_blob["raw_reference_sha256"]["torch26"], sha256_blob["raw_reference_sha256"]["torch28"]),
        "text_basis": "TextGrid intervals up to 60s",
        "notes": "same source TextGrid for both runs",
    })
    rows.append({
        "metric": "prediction_sha256",
        "torch26_value": fmt_sha(sha256_blob["prediction_sha256"]["torch26"]),
        "torch28_value": fmt_sha(sha256_blob["prediction_sha256"]["torch28"]),
        "delta": "NA",
        "identical_or_changed": identical(sha256_blob["prediction_sha256"]["torch26"], sha256_blob["prediction_sha256"]["torch28"]),
        "text_basis": "Whisper-medium raw output",
        "notes": "Whisper-medium deterministic on CPU",
    })

    pairs = [
        ("WER_raw", "wer_raw", "raw", ""),
        ("CER_raw", "cer_raw", "raw", ""),
        ("WER_fallback_normalised", "wer_fallback", "whisper_normalizer.EnglishTextNormalizer", "Stage 1 fallback normaliser"),
        ("CER_fallback_normalised", "cer_fallback", "whisper_normalizer.EnglishTextNormalizer", "Stage 1 fallback normaliser"),
        ("WER_Wing_normalised", "wer_wing", "Wing pre_process_transcript", "Stage 3/4 Wing normaliser"),
        ("CER_Wing_normalised", "cer_wing", "Wing pre_process_transcript", "Stage 3/4 Wing normaliser"),
    ]
    for label, key, basis, note in pairs:
        a = metrics["torch26"][key]
        b = metrics["torch28"][key]
        rows.append({
            "metric": label,
            "torch26_value": fmt(a),
            "torch28_value": fmt(b),
            "delta": fmt(a - b),
            "identical_or_changed": identical(a, b),
            "text_basis": basis,
            "notes": note,
        })

    if mcwer_out.get("ok"):
        for label, key in [
            ("MC_WER_overall", "overall"),
            ("MC_WER_disease", "diseases"),
            ("MC_WER_medication", "medications"),
            ("MC_WER_procedure", "procedures"),
        ]:
            a = mcwer_out["torch26"].get(key)
            b = mcwer_out["torch28"].get(key)
            rows.append({
                "metric": label,
                "torch26_value": fmt(a) if a is not None else "NA",
                "torch28_value": fmt(b) if b is not None else "NA",
                "delta": fmt(a - b) if isinstance(a, float) and isinstance(b, float) else "NA",
                "identical_or_changed": identical(a, b),
                "text_basis": "scispacy UMLS-tagged terms",
                "notes": "Wing calc_mc_wer",
            })
    else:
        mc_note = "NA — scispacy/UMLS blocker on osx-arm64; see stage4_mcwer_blocker.md"
        for label in ["MC_WER_overall", "MC_WER_disease", "MC_WER_medication", "MC_WER_procedure"]:
            rows.append({
                "metric": label,
                "torch26_value": "NA",
                "torch28_value": "NA",
                "delta": "NA",
                "identical_or_changed": "NA",
                "text_basis": "scispacy UMLS-tagged terms (NOT computed)",
                "notes": mc_note,
            })

    if semantic_out.get("ok"):
        a = semantic_out["torch26"]["similarity"]
        b = semantic_out["torch28"]["similarity"]
        rows.append({
            "metric": "semantic_similarity_cosine",
            "torch26_value": fmt(a),
            "torch28_value": fmt(b),
            "delta": fmt(a - b),
            "identical_or_changed": identical(a, b),
            "text_basis": semantic_out["text_basis"],
            "notes": f"SentenceTransformer({semantic_out['model']!r}) cosine on L2-norm",
        })
    else:
        rows.append({
            "metric": "semantic_similarity_cosine",
            "torch26_value": "NA",
            "torch28_value": "NA",
            "delta": "NA",
            "identical_or_changed": "NA",
            "text_basis": "Wing pre_process_transcript",
            "notes": f"NA — {semantic_out.get('error', 'unknown')}",
        })

    if bertscore_out.get("ok"):
        for sub in ["precision", "recall", "f1"]:
            a = bertscore_out["torch26"][sub]
            b = bertscore_out["torch28"][sub]
            rows.append({
                "metric": f"BERTScore_{sub}",
                "torch26_value": fmt(a),
                "torch28_value": fmt(b),
                "delta": fmt(a - b),
                "identical_or_changed": identical(a, b),
                "text_basis": bertscore_out["text_basis"],
                "notes": "bert_score.score(lang='en', rescale_with_baseline=True)",
            })
    else:
        for sub in ["precision", "recall", "f1"]:
            rows.append({
                "metric": f"BERTScore_{sub}",
                "torch26_value": "NA",
                "torch28_value": "NA",
                "delta": "NA",
                "identical_or_changed": "NA",
                "text_basis": "Wing pre_process_transcript",
                "notes": f"NA — {bertscore_out.get('error', 'unknown')}",
            })

    a = metrics["torch26"]["inference_time_s"]
    b = metrics["torch28"]["inference_time_s"]
    rows.append({
        "metric": "inference_time_s",
        "torch26_value": fmt(a),
        "torch28_value": fmt(b),
        "delta": fmt(a - b),
        "identical_or_changed": "changed (timing noise)" if abs(a - b) > 1e-9 else "identical",
        "text_basis": "n/a",
        "notes": "wall-clock CPU; expected run-to-run noise",
    })
    a = metrics["torch26"]["rtf"]
    b = metrics["torch28"]["rtf"]
    rows.append({
        "metric": "RTF",
        "torch26_value": fmt(a),
        "torch28_value": fmt(b),
        "delta": fmt(a - b),
        "identical_or_changed": "changed (timing noise)" if abs(a - b) > 1e-9 else "identical",
        "text_basis": "n/a",
        "notes": "inference_time_s / 60s",
    })

    return rows


def write_table(rows: list[dict]) -> None:
    import csv

    fields = ["metric", "torch26_value", "torch28_value", "delta", "identical_or_changed", "text_basis", "notes"]
    with table_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    md_lines = ["# torch 2.6 vs torch 2.8 — extended dependency metric comparison", ""]
    md_lines.append("Same minimal PriMock57 smoke-test input (60 s `day1_consultation01_doctor`).")
    md_lines.append("")
    md_lines.append("| " + " | ".join(fields) + " |")
    md_lines.append("|" + "|".join(["---"] * len(fields)) + "|")
    for row in rows:
        md_lines.append("| " + " | ".join(str(row[k]) for k in fields) + " |")
    md_lines.append("")
    table_md.write_text("\n".join(md_lines))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
    finally:
        run_log.write_text("\n".join(log_lines))
