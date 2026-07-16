#!/usr/bin/env python3
"""Time-boxed catch-up artefacts for M2 (2026-06-10)."""

from __future__ import annotations

import csv
import re
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "m2" / "catchup_jun10"
DATE = "2026-06-10"

TIER1 = ROOT / "logs" / "primock57_tier1"
PRIMOCK = ROOT / "logs" / "primock57_smoke_test" / "primock57" / "transcripts"

MEDICAL_TERMS_RAW = [
    "diabetes", "blood pressure", "metformin", "losartan", "amlodipine",
    "hypertension", "medication", "condition", "prescription", "dose",
    "tablet", "mg",
]

_PUNCT = string.punctuation


def esc_cell(s: str) -> str:
    return s.replace("|", "\\|")


def normalise_word(w: str) -> str:
    return w.lower().strip(_PUNCT)


def medical_lookup() -> tuple[set[str], list[tuple[str, ...]]]:
    singles: set[str] = set()
    multis: list[tuple[str, ...]] = []
    for term in MEDICAL_TERMS_RAW:
        toks = tuple(t.lower() for t in term.split())
        (singles.add(toks[0]) if len(toks) == 1 else multis.append(toks))
    return singles, multis


def parse_textgrid_phrases(tg_path: Path) -> list[dict]:
    s = tg_path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.findall(
        r"xmin\s*=\s*([0-9.]+)\s*\n\s*xmax\s*=\s*([0-9.]+)\s*\n\s*text\s*=\s*\"(.*?)\"",
        s,
        flags=re.DOTALL,
    )
    out = []
    for xmin, xmax, text in blocks:
        text = text.strip()
        if not text:
            continue
        out.append({"t_start": float(xmin), "t_end": float(xmax), "text": text})
    return out


def load_hyp_words(csv_path: Path) -> list[str]:
    words = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            words.append(row["word"])
    return words


def load_hyp_norms(csv_path: Path) -> list[str]:
    norms = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            norms.append(row["norm"])
    return norms


def words_to_phrases(words: list[str]) -> list[str]:
    phrases: list[str] = []
    buf: list[str] = []
    for w in words:
        buf.append(w)
        stripped = w.rstrip()
        if stripped.endswith(("...", "?", "!")) or (
            stripped.endswith(".") and not stripped.endswith("...")
        ):
            phrases.append(" ".join(buf))
            buf = []
    if buf:
        phrases.append(" ".join(buf))
    return phrases


def norm_phrase(text: str) -> str:
    text = re.sub(r"<UNSURE>.*?</UNSURE>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<UNIN\s*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<INAUDIBLE_SPEECH\s*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip().lower()
    text = re.sub(rf"[{re.escape(_PUNCT)}]", "", text)
    return text


def align_phrases(ref_phrases: list[str], hyp_phrases: list[str]) -> list[tuple[int | None, int | None]]:
    ref_norms = [norm_phrase(p) for p in ref_phrases]
    hyp_norms = [norm_phrase(p) for p in hyp_phrases]
    m, n = len(ref_norms), len(hyp_norms)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    bt = [[""] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i
        bt[i][0] = "D"
    for j in range(1, n + 1):
        dp[0][j] = j
        bt[0][j] = "I"
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            match = ref_norms[i - 1] == hyp_norms[j - 1]
            sub = dp[i - 1][j - 1] + (0 if match else 1)
            dele = dp[i - 1][j] + 1
            ins = dp[i][j - 1] + 1
            best = min(sub, dele, ins)
            dp[i][j] = best
            if best == sub:
                bt[i][j] = "M" if match else "S"
            elif best == dele:
                bt[i][j] = "D"
            else:
                bt[i][j] = "I"
    pairs: list[tuple[int | None, int | None]] = []
    i, j = m, n
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in {"M", "S"}:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == "D":
            pairs.append((i - 1, None))
            i -= 1
        elif op == "I":
            pairs.append((None, j - 1))
            j -= 1
        else:
            if i > 0:
                pairs.append((i - 1, None))
                i -= 1
            elif j > 0:
                pairs.append((None, j - 1))
                j -= 1
    pairs.reverse()
    return pairs


def yes_trail_stats(norms: list[str]) -> tuple[int, int]:
    """Return (start_hyp_idx, run_length) for longest consecutive 'yes' run."""
    best_start, best_len = 0, 0
    cur_start, cur_len = 0, 0
    for i, n in enumerate(norms):
        if n == "yes":
            if cur_len == 0:
                cur_start = i
            cur_len += 1
        else:
            if cur_len > best_len:
                best_start, best_len = cur_start, cur_len
            cur_len = 0
    if cur_len > best_len:
        best_start, best_len = cur_start, cur_len
    return best_start, best_len


def trailing_repetition(norms: list[str], min_n: int = 2, min_repeats: int = 5) -> tuple[int, int]:
    """Return (longest_run_length in words, n_distinct_repeating_ngrams)."""
    L = len(norms)
    best_words = 0
    patterns: set[tuple[str, ...]] = set()
    max_n = min(8, L // min_repeats) if L >= min_n * min_repeats else 0
    for n in range(min_n, max_n + 1):
        i = 0
        while i <= L - n * min_repeats:
            pat = tuple(norms[i : i + n])
            k = 1
            while i + k * n + n <= L and tuple(norms[i + k * n : i + (k + 1) * n]) == pat:
                k += 1
            if k >= min_repeats:
                patterns.add(pat)
                best_words = max(best_words, k * n)
            i += 1
    return best_words, len(patterns)


def count_med_in_uncertain_spans(tg_path: Path) -> int:
    singles, multis = medical_lookup()
    s = tg_path.read_text(encoding="utf-8", errors="ignore")
    texts = re.findall(r'text\s*=\s*"(.*?)"', s, flags=re.DOTALL)
    count = 0
    for raw in texts:
        raw = raw.strip()
        if not raw:
            continue
        spans: list[str] = []
        for m in re.finditer(r"<UNSURE>(.*?)</UNSURE>", raw, flags=re.IGNORECASE | re.DOTALL):
            spans.append(m.group(1))
        for m in re.finditer(r"<UNIN\s*/>", raw, flags=re.IGNORECASE):
            # UNIN marks adjacent token as uncertain; grab neighbouring word after tag
            spans.append(raw[m.end() : m.end() + 40])
        for span in spans:
            words = [normalise_word(w) for w in span.split() if w]
            norms = words
            tagged = [False] * len(words)
            for multi in multis:
                Lm = len(multi)
                for i in range(0, len(norms) - Lm + 1):
                    if tuple(norms[i : i + Lm]) == multi:
                        for j in range(i, i + Lm):
                            tagged[j] = True
            for i, n in enumerate(norms):
                if n in singles and not tagged[i]:
                    tagged[i] = True
            count += sum(tagged)
    return count


def build_side_by_side() -> tuple[Path, int, int]:
    cid = "day2_consultation09"
    tg = PRIMOCK / f"{cid}_patient.TextGrid"
    hyp_csv = TIER1 / cid / "word_confidence.csv"
    ref_phrases = parse_textgrid_phrases(tg)
    hyp_words = load_hyp_words(hyp_csv)
    hyp_norms = load_hyp_norms(hyp_csv)
    yes_start, yes_len = yes_trail_stats(hyp_norms)

    hyp_prefix = hyp_words[:yes_start]
    hyp_prefix_phrases = words_to_phrases(hyp_prefix)
    hyp_prefix_text = " ".join(hyp_prefix)
    pairs = align_phrases([p["text"] for p in ref_phrases], hyp_prefix_phrases)

    tingling_ref = next(
        (p for p in ref_phrases if "tingling" in p["text"].lower() and "face" in p["text"].lower()),
        ref_phrases[-1],
    )

    # Phase 1: prefix pairs where alignment found a hyp match, ref before trail onset
    phase1: list[tuple[str, str, str, str]] = []
    for ri, hi in pairs:
        if ri is None or hi is None:
            continue
        ref = ref_phrases[ri]
        if ref["t_start"] >= tingling_ref["t_start"]:
            continue
        phase1.append((
            f"{ref['t_start']:.1f}s–{ref['t_end']:.1f}s",
            ref["text"],
            hyp_prefix_phrases[hi],
            "",
        ))
    metformin_ref = next(p for p in ref_phrases if "metformin" in p["text"].lower())
    last_hyp_phrase = hyp_prefix_phrases[-1] if hyp_prefix_phrases else ""

    out_path = OUT / f"day2_consultation09_side_by_side_{DATE}.md"
    lines = [
        "# day2_consultation09 — patient channel side-by-side",
        "",
        "Pre-VAD baseline · patient channel only · Whisper large-v3 greedy (`whisper_timestamped`).",
        "",
        f"**Headline:** after the real content ends (~hyp_idx {yes_start - 1}), the model hallucinates "
        f"**Yes.** ×**{yes_len}** (through hyp_idx {yes_start + yes_len - 1}). "
        "Word alignment maps **Metformin → Yes.** at conf **0.978**.",
        "",
        "## Phase 1 — early consult (phrase alignment on pre-trail hypothesis)",
        "",
        "Greedy phrase alignment between TextGrid intervals and hypothesis *before* the Yes. trail.",
        "",
        "| Ref time | Reference (TextGrid) | Hypothesis (Whisper) |",
        "|----------|----------------------|----------------------|",
    ]
    for t, ref, hyp, _ in phase1[:12]:
        lines.append(f"| {t} | {esc_cell(ref)} | {esc_cell(hyp)} |")

    lines += [
        "",
        "## Phase 2 — divergence (trail onset)",
        "",
        "| Ref time | Reference (TextGrid) | Hypothesis (Whisper) | Notes |",
        "|----------|----------------------|----------------------|-------|",
        f"| {tingling_ref['t_start']:.1f}s–{tingling_ref['t_end']:.1f}s "
        f"| {esc_cell(tingling_ref['text'])} "
        f"| **{esc_cell(last_hyp_phrase)}** "
        f"| Last substantive hyp phrase before trail |",
        f"| {tingling_ref['t_end']:.1f}s–{ref_phrases[-1]['t_end']:.1f}s "
        f"| *(+{sum(1 for p in ref_phrases if p['t_start'] > tingling_ref['t_end'])} ref phrases: "
        "meds, allergies, family hx, alcohol, close-out)* "
        f"| 🔴 **Yes. Yes. Yes. …** *(×{yes_len} words, hyp_idx {yes_start}–{yes_start + yes_len - 1})* "
        f"| 🔴 **YES TRAIL** — model stops producing reference content |",
        "",
        "## Phase 3 — medical concept row (alignment artefact)",
        "",
        "| Ref time | Reference (TextGrid) | Hypothesis (word-align) | Notes |",
        "|----------|----------------------|-------------------------|-------|",
        f"| {metformin_ref['t_start']:.1f}s–{metformin_ref['t_end']:.1f}s "
        f"| {esc_cell(metformin_ref['text'])} "
        f"| **Yes.** | 🔴 **METFORMIN → Yes.** conf_mean=0.978; losartan & Amlodipine also → Yes. |",
        "",
        "## Full pre-trail hypothesis (for context)",
        "",
        f"> {hyp_prefix_text}",
        "",
        "## Key numbers for catch-up",
        "",
        f"- Yes. trail length: **{yes_len}** consecutive tokens",
        f"- Trail starts at hyp_idx: **{yes_start}**",
        f"- Reference audio continues ~**{ref_phrases[-1]['t_end'] - tingling_ref['t_end']:.0f} s** after last real hyp content",
        f"- High-confidence wrong medical rows (both consultations): see `high_conf_wrong_{DATE}.md`",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path, yes_start, yes_len


def write_trailing_rep_csv() -> Path:
    out_path = OUT / f"trailing_repetition_{DATE}.csv"
    rows_out = []
    for cid in ("day2_consultation09", "day1_consultation14"):
        norms = load_hyp_norms(TIER1 / cid / "word_confidence.csv")
        longest, n_distinct = trailing_repetition(norms)
        rows_out.append({
            "consultation_id": cid,
            "longest_run_length": longest,
            "n_distinct_repeats": n_distinct,
        })
    with out_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["consultation_id", "longest_run_length", "n_distinct_repeats"])
        wr.writeheader()
        wr.writerows(rows_out)
    return out_path


def write_high_conf_wrong_md() -> tuple[Path, int]:
    master = TIER1 / "mc_join_master.csv"
    rows = []
    med_term_by_key: dict[tuple[str, str], str] = {}
    for jc in TIER1.glob("*/mc_join_table.csv"):
        with jc.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                med_term_by_key[(r["consultation_id"], r["reference_word"])] = r.get("med_term", "")
    with master.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["alignment_type"] == "sub" and float(r["conf_mean"]) > 0.9:
                r["med_term"] = med_term_by_key.get(
                    (r["consultation_id"], r["reference_word"]), ""
                )
                rows.append(r)
    rows.sort(
        key=lambda r: (
            0 if r["consultation_id"] == "day2_consultation09" and "metformin" in r.get("med_term", "").lower() else 1,
            -float(r["conf_mean"]),
        )
    )
    out_path = OUT / f"high_conf_wrong_{DATE}.md"
    lines = [
        "# High-confidence wrong substitutions (conf_mean > 0.9, alignment=sub)",
        "",
        "Source: `logs/primock57_tier1/mc_join_master.csv`",
        "",
        "| reference_word | hypothesis_word | confidence | consultation_id | med_term |",
        "|----------------|-----------------|------------|-----------------|----------|",
    ]
    for r in rows[:5]:
        lines.append(
            f"| {r['reference_word']} | {r['hypothesis_word']} | {float(r['conf_mean']):.3f} "
            f"| {r['consultation_id']} | {r.get('med_term', '')} |"
        )
    lines.append("")
    lines.append(f"*{len(rows)} rows total match filter; showing {min(5, len(rows))}.*")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path, len(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    side_path, _, yes_len = build_side_by_side()
    print(f"[1] wrote {side_path}")
    rep_path = write_trailing_rep_csv()
    print(f"[2] wrote {rep_path}")
    hc_path, hc_count = write_high_conf_wrong_md()
    print(f"[3] wrote {hc_path}")

    unin_count = 0
    for cid in ("day1_consultation14", "day2_consultation09"):
        unin_count += count_med_in_uncertain_spans(PRIMOCK / f"{cid}_patient.TextGrid")
    unin_line = (
        f"medical_concept_words_in_UNIN_or_UNSURE_spans "
        f"(day1_consultation14 + day2_consultation09): {unin_count}"
    )
    (OUT / f"unin_unsure_audit_{DATE}.txt").write_text(unin_line + "\n", encoding="utf-8")
    print(f"[5] {unin_line}")

    print()
    print("=== CATCHUP SNAPSHOT ===")
    print(f"day2_consultation09 Yes. run length: {yes_len}")
    print(f"high_conf_wrong_count (sub, conf>0.9): {hc_count}")


if __name__ == "__main__":
    main()
