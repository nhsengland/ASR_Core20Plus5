"""
Medical-concept x whisper-timestamped confidence join, for MVP2.

Two stages, gated by --stage:
  tag : read a PriMock57 *.TextGrid, strip <UNIN/> and <UNSURE>...</UNSURE>
        markup (treat as missing/uncertain, not content), tokenise to words,
        and tag each word against a hardcoded medical-term list.
        Writes <out_dir>/reference_tagged.csv with columns:
            ref_idx, word, norm, is_medical, med_term

  join : (Step 5 placeholder) align hypothesis words from
         <out_dir>/word_confidence.csv to the tagged reference and write
         <out_dir>/mc_join_table.csv.

  all  : run tag then join.

Hardcoded medical terms (LLM-tagged stand-in, until UMLS on AWS):
    diabetes, blood pressure, metformin, losartan, amlodipine,
    hypertension, medication, condition, prescription, dose, tablet, mg
"""

from __future__ import annotations

import argparse
import csv
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MEDICAL_TERMS_RAW = [
    "diabetes", "blood pressure", "metformin", "losartan", "amlodipine",
    "hypertension", "medication", "condition", "prescription", "dose",
    "tablet", "mg",
]

_PUNCT_STRIP = string.punctuation


def normalise_word(w: str) -> str:
    return w.lower().strip(_PUNCT_STRIP)


def medical_lookup() -> tuple[set[str], list[tuple[str, ...]]]:
    """Return (single_token_terms_lc, multi_token_term_sequences_lc)."""
    singles: set[str] = set()
    multis: list[tuple[str, ...]] = []
    for term in MEDICAL_TERMS_RAW:
        toks = tuple(t.lower() for t in term.split())
        if len(toks) == 1:
            singles.add(toks[0])
        else:
            multis.append(toks)
    return singles, multis


def extract_textgrid_intervals(tg_path: Path) -> list[str]:
    s = tg_path.read_text(encoding="utf-8", errors="ignore")
    raw = re.findall(r'text\s*=\s*"(.*?)"', s)
    out: list[str] = []
    for t in raw:
        t = t.strip()
        if not t:
            continue
        if t.lower() in {"sp", "sil"}:
            continue
        out.append(t)
    return out


def strip_primock_tags(text: str) -> str:
    """Strip <UNIN/> (missing) and <UNSURE>...</UNSURE> (uncertain) markup,
    including the inner text of <UNSURE>, per user direction (treat as
    missing/uncertain, not content)."""
    text = re.sub(r"<UNSURE>.*?</UNSURE>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<UNIN\s*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<INAUDIBLE_SPEECH\s*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenise(text: str) -> list[str]:
    return [w for w in text.split() if w]


def tag_reference(tg_path: Path) -> list[dict]:
    intervals = extract_textgrid_intervals(tg_path)
    cleaned = strip_primock_tags(" ".join(intervals))
    words = tokenise(cleaned)
    norms = [normalise_word(w) for w in words]

    singles, multis = medical_lookup()

    is_med = [False] * len(words)
    term_hit: list[str] = [""] * len(words)

    for multi in multis:
        L = len(multi)
        for i in range(0, len(norms) - L + 1):
            window = tuple(norms[i:i + L])
            if window == multi:
                phrase = " ".join(multi)
                for j in range(i, i + L):
                    is_med[j] = True
                    term_hit[j] = phrase

    for i, n in enumerate(norms):
        if n in singles and not is_med[i]:
            is_med[i] = True
            term_hit[i] = n

    rows: list[dict] = []
    for idx, (w, n, m, t) in enumerate(zip(words, norms, is_med, term_hit)):
        rows.append(
            {
                "ref_idx": idx,
                "word": w,
                "norm": n,
                "is_medical": m,
                "med_term": t,
            }
        )
    return rows


def write_reference_tagged(rows: list[dict], out_csv: Path) -> None:
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["ref_idx", "word", "norm", "is_medical", "med_term"],
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "is_medical": "true" if r["is_medical"] else "false"})


def stage_tag(textgrid: Path, out_dir: Path) -> int:
    if not textgrid.exists():
        print(f"[FATAL] textgrid missing: {textgrid}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = tag_reference(textgrid)
    out_csv = out_dir / "reference_tagged.csv"
    write_reference_tagged(rows, out_csv)

    n_total = len(rows)
    med_rows = [r for r in rows if r["is_medical"]]
    by_term: dict[str, int] = {}
    for r in med_rows:
        by_term[r["med_term"]] = by_term.get(r["med_term"], 0) + 1

    print("=== stage: tag ===")
    print(f"textgrid              : {textgrid}")
    print(f"out csv               : {out_csv}")
    print(f"total ref words       : {n_total}")
    print(f"medical word count    : {len(med_rows)}")
    print()
    print("hits by term (count) :")
    for term, c in sorted(by_term.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {term:<20s} {c}")
    print()
    print("medical word occurrences (ref_idx | word | norm | med_term):")
    for r in med_rows:
        print(f"  {r['ref_idx']:<5d} {r['word']:<20s} {r['norm']:<20s} {r['med_term']}")
    return 0


def read_reference_tagged(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "ref_idx": int(r["ref_idx"]),
                    "word": r["word"],
                    "norm": r["norm"],
                    "is_medical": str(r["is_medical"]).lower() == "true",
                    "med_term": r["med_term"],
                }
            )
    return rows


def read_hypothesis_words(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            conf_raw = r.get("confidence", "")
            conf = float(conf_raw) if conf_raw not in {"", None} else None
            word = r.get("word", "")
            rows.append(
                {
                    "hyp_idx": i,
                    "word": word,
                    "norm": normalise_word(word),
                    "confidence": conf,
                }
            )
    return rows


def align_ref_to_hyp(ref_norms: list[str], hyp_norms: list[str]) -> dict[int, int]:
    """Global Levenshtein alignment; map each reference index to one hypothesis index
    when that reference token aligns to a hypothesis token.

    Edit costs: match=0, sub=1, insert=1, delete=1.
    """
    m, n = len(ref_norms), len(hyp_norms)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    bt = [[""] * (n + 1) for _ in range(m + 1)]  # M/S/I/D

    for i in range(1, m + 1):
        dp[i][0] = i
        bt[i][0] = "D"  # delete ref token
    for j in range(1, n + 1):
        dp[0][j] = j
        bt[0][j] = "I"  # insert hyp token

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            is_match = ref_norms[i - 1] == hyp_norms[j - 1]
            sub_cost = dp[i - 1][j - 1] + (0 if is_match else 1)
            del_cost = dp[i - 1][j] + 1
            ins_cost = dp[i][j - 1] + 1
            best = min(sub_cost, del_cost, ins_cost)
            dp[i][j] = best
            # deterministic tie-break: match/sub > delete > insert
            if best == sub_cost:
                bt[i][j] = "M" if is_match else "S"
            elif best == del_cost:
                bt[i][j] = "D"
            else:
                bt[i][j] = "I"

    mapping: dict[int, int] = {}
    i, j = m, n
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in {"M", "S"}:
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif op == "D":
            i -= 1
        elif op == "I":
            j -= 1
        else:
            # fallback for (0,0) / unexpected
            if i > 0:
                i -= 1
            elif j > 0:
                j -= 1

    return mapping


def write_mc_join(rows: list[dict], out_csv: Path) -> None:
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "ref_idx",
                "ref_word",
                "ref_norm",
                "med_term",
                "hyp_idx",
                "hyp_word",
                "hyp_norm",
                "confidence",
                "correct",
            ],
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def stage_join(_textgrid: Path, out_dir: Path) -> int:
    ref_csv = out_dir / "reference_tagged.csv"
    hyp_csv = out_dir / "word_confidence.csv"
    out_csv = out_dir / "mc_join_table.csv"

    if not ref_csv.exists():
        print(f"[FATAL] missing reference tags: {ref_csv}", file=sys.stderr)
        return 1
    if not hyp_csv.exists():
        print(f"[FATAL] missing hypothesis confidence csv: {hyp_csv}", file=sys.stderr)
        return 1

    ref_rows = read_reference_tagged(ref_csv)
    hyp_rows = read_hypothesis_words(hyp_csv)
    ref_norms = [r["norm"] for r in ref_rows]
    hyp_norms = [h["norm"] for h in hyp_rows]
    mapping = align_ref_to_hyp(ref_norms, hyp_norms)

    med_ref_rows = [r for r in ref_rows if r["is_medical"]]
    join_rows: list[dict] = []
    for r in med_ref_rows:
        ridx = r["ref_idx"]
        hidx = mapping.get(ridx)
        if hidx is None:
            join_rows.append(
                {
                    "ref_idx": ridx,
                    "ref_word": r["word"],
                    "ref_norm": r["norm"],
                    "med_term": r["med_term"],
                    "hyp_idx": "",
                    "hyp_word": "",
                    "hyp_norm": "",
                    "confidence": "",
                    "correct": "false",
                }
            )
            continue

        h = hyp_rows[hidx]
        is_correct = h["norm"] == r["norm"]
        join_rows.append(
            {
                "ref_idx": ridx,
                "ref_word": r["word"],
                "ref_norm": r["norm"],
                "med_term": r["med_term"],
                "hyp_idx": h["hyp_idx"],
                "hyp_word": h["word"],
                "hyp_norm": h["norm"],
                "confidence": "" if h["confidence"] is None else h["confidence"],
                "correct": "true" if is_correct else "false",
            }
        )

    write_mc_join(join_rows, out_csv)

    n_correct = sum(1 for r in join_rows if r["correct"] == "true")
    print("=== stage: join ===")
    print(f"reference csv         : {ref_csv}")
    print(f"hypothesis csv        : {hyp_csv}")
    print(f"out csv               : {out_csv}")
    print(f"medical rows joined   : {len(join_rows)}")
    print(f"correct               : {n_correct}")
    print(f"incorrect/missing     : {len(join_rows) - n_correct}")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--textgrid", type=Path, required=True,
        help="path to the PriMock57 *.TextGrid reference",
    )
    p.add_argument(
        "--out_dir", type=Path, required=True,
        help="directory to write reference_tagged.csv (and later mc_join_table.csv) into",
    )
    p.add_argument(
        "--stage", choices=("tag", "join", "all"), default="tag",
        help="which stage to run (default: tag)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.stage == "tag":
        return stage_tag(args.textgrid, args.out_dir)
    if args.stage == "join":
        return stage_join(args.textgrid, args.out_dir)
    rc = stage_tag(args.textgrid, args.out_dir)
    if rc != 0:
        return rc
    return stage_join(args.textgrid, args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
