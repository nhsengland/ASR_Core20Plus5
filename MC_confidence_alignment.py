"""MC–confidence alignment: graded/flat join + concept rollup + substitution audit."""
from __future__ import annotations

import csv
import math
from collections import OrderedDict
from pathlib import Path

import whisper_logprob as wlp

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
    "semantic_type",
    "concept_id",
]

CONCEPT_JOIN_FIELDS = [
    "consultation_id",
    "concept_id",
    "med_term",
    "CUI",
    "semantic_type",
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

SUB_AUDIT_FIELDS = [
    "consultation_id",
    "ref_idx",
    "ref_word",
    "hyp_word",
    "med_term",
    "CUI",
    "semantic_type",
    "conf_mean",
    "ref_context",
    "hyp_context",
]


def _geo_mean_conf(values: list[float]) -> float | None:
    if not values:
        return None
    logs = [math.log(max(v, 1e-12)) for v in values]
    return round(math.exp(sum(logs) / len(logs)), 6)


def _is_medical(row: dict) -> bool:
    v = row.get("is_medical")
    if isinstance(v, bool):
        return v
    return str(v).lower() == "true"


def build_word_join(
    consultation_id: str,
    ref_rows: list[dict],
    hyp_rows: list[dict],
    *,
    align_mode: str = "graded",
) -> tuple[list[dict], dict[int, tuple[str, int | None]]]:
    graded = align_mode != "flat"
    ref_norms = [r["norm"] for r in ref_rows]
    hyp_norms = [h["norm"] for h in hyp_rows]
    mapping = wlp.align(ref_norms, hyp_norms, graded=graded)

    join_rows: list[dict] = []
    concept_serial = 0
    prev_key: tuple[str, str] | None = None

    for r in ref_rows:
        if not _is_medical(r):
            continue
        term = (r.get("med_term") or "").strip().lower()
        cui = (r.get("CUI") or r.get("cui") or "").strip()
        key = (term, cui)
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
                    "CUI": cui,
                    "is_correct": "true" if is_correct else "false",
                    "conf_mean": h.get("conf_mean", ""),
                    "conf_last": h.get("conf_last", ""),
                    "conf_first": h.get("conf_first", ""),
                    "alignment_type": op,
                    "med_term": r.get("med_term", ""),
                    "semantic_type": r.get("semantic_type", ""),
                    "concept_id": concept_id,
                    "_ref_idx": r["ref_idx"],
                    "_hyp_idx": hidx,
                }
            )
        else:
            join_rows.append(
                {
                    "consultation_id": consultation_id,
                    "reference_word": r["word"],
                    "hypothesis_word": "",
                    "CUI": cui,
                    "is_correct": "false",
                    "conf_mean": "",
                    "conf_last": "",
                    "conf_first": "",
                    "alignment_type": "del",
                    "med_term": r.get("med_term", ""),
                    "semantic_type": r.get("semantic_type", ""),
                    "concept_id": concept_id,
                    "_ref_idx": r["ref_idx"],
                    "_hyp_idx": None,
                }
            )
    return join_rows, mapping


def build_concept_join(word_join_rows: list[dict]) -> list[dict]:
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
                "semantic_type": members[0].get("semantic_type", ""),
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


def _context(words: list[str], idx: int | None, window: int = 5) -> str:
    if idx is None or idx < 0 or idx >= len(words):
        return ""
    lo = max(0, idx - window)
    hi = min(len(words), idx + window + 1)
    return " ".join(words[lo:hi])


def build_substitution_audit(
    consultation_id: str,
    ref_rows: list[dict],
    hyp_rows: list[dict],
    word_join_rows: list[dict],
    *,
    window: int = 5,
) -> list[dict]:
    ref_words = [r["word"] for r in ref_rows]
    hyp_words = [h["word"] for h in hyp_rows]
    out: list[dict] = []
    for m in word_join_rows:
        if m.get("alignment_type") != "sub":
            continue
        ridx = m.get("_ref_idx")
        hidx = m.get("_hyp_idx")
        out.append(
            {
                "consultation_id": consultation_id,
                "ref_idx": ridx if ridx is not None else "",
                "ref_word": m.get("reference_word", ""),
                "hyp_word": m.get("hypothesis_word", ""),
                "med_term": m.get("med_term", ""),
                "CUI": m.get("CUI", ""),
                "semantic_type": m.get("semantic_type", ""),
                "conf_mean": m.get("conf_mean", ""),
                "ref_context": _context(ref_words, ridx if isinstance(ridx, int) else None, window),
                "hyp_context": _context(hyp_words, hidx if isinstance(hidx, int) else None, window),
            }
        )
    return out


def write_csv(path: Path, fieldnames: list[str], rows: list[dict], headers: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        for h in headers or []:
            f.write(f"# {h}\n")
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def run_alignment_stack(
    consultation_id: str,
    ref_rows: list[dict],
    hyp_rows: list[dict],
    out_dir: Path,
    *,
    mc_mode: str,
    align_mode: str,
    headers: list[str] | None = None,
) -> dict:
    word_join, mapping = build_word_join(
        consultation_id, ref_rows, hyp_rows, align_mode=align_mode
    )
    concept_join = build_concept_join(word_join)
    sub_audit = build_substitution_audit(consultation_id, ref_rows, hyp_rows, word_join)

    suffix = f"{mc_mode}"
    if align_mode != "graded":
        suffix = f"{mc_mode}_{align_mode}"

    write_csv(out_dir / f"mc_join_table_{suffix}.csv", JOIN_FIELDS, word_join, headers)
    write_csv(
        out_dir / f"mc_concept_join_table_{suffix}.csv",
        CONCEPT_JOIN_FIELDS,
        concept_join,
        headers,
    )
    write_csv(
        out_dir / f"substitution_audit_{suffix}.csv",
        SUB_AUDIT_FIELDS,
        sub_audit,
        headers,
    )
    return {
        "word_join": word_join,
        "concept_join": concept_join,
        "sub_audit": sub_audit,
        "mapping": mapping,
        "suffix": suffix,
    }
