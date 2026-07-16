#!/usr/bin/env python3
"""
Tier 1 analysis: medical-concept x word-confidence calibration on PriMock57.

Self-contained. Does NOT modify any existing pipeline code. The only mutation of
third-party behaviour is a runtime monkey-patch of
whisper_timestamped.transcribe.round_confidence that captures the per-word
per-token logprob tensor (which the library otherwise discards) so we can derive
three confidence arms per word:

    conf_mean  = exp(mean(token_logprobs))   # matches library default `confidence`
    conf_last  = exp(token_logprobs[-1])
    conf_first = exp(token_logprobs[0])

Pipeline per consultation: transcribe -> align -> strip UNIN/UNSURE -> tag ->
join table. Model is loaded once and reused across all consultations in this
process.

Steps:
  1. Select top-N patient consultations by medical-concept count (text only).
  2. Transcribe selected (resumable; skip if mc_join_table.csv exists).
  3. Master join table.
  4. AUROC + bootstrap CI + Mann-Whitney U per arm.
  5. Mapping artefact rate by alignment type.
  6. Qualitative 2x2 confidence/correctness table.
"""

from __future__ import annotations

import argparse
import csv
import functools
import math
import re
import string
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIMOCK = ROOT / "logs" / "primock57_smoke_test" / "primock57"
TRANSCRIPTS = PRIMOCK / "transcripts"
AUDIO_DIR = PRIMOCK / "audio"
TIER1_DIR = ROOT / "logs" / "primock57_tier1"
MODEL_CACHE = ROOT / ".whisper_cache"

MODEL_NAME = "large-v3"
DEVICE = "cpu"
LANGUAGE = "en"

MEDICAL_TERMS_RAW = [
    "diabetes", "blood pressure", "metformin", "losartan", "amlodipine",
    "hypertension", "medication", "condition", "prescription", "dose",
    "tablet", "mg",
]

_PUNCT_STRIP = string.punctuation


# --------------------------------------------------------------------------- #
# Monkey-patch: capture per-token logprobs before the library discards them.
# --------------------------------------------------------------------------- #
def install_logprob_capture() -> dict:
    """Patch round_confidence to attach token_logprobs to each word dict.

    Returns a small stats dict updated as the patch fires, for diagnostics.
    """
    import importlib

    # NB: the package's __init__ binds the `transcribe` *function* onto the
    # `whisper_timestamped` namespace, shadowing the submodule attribute, so we
    # must load the submodule explicitly rather than via attribute access.
    wtt = importlib.import_module("whisper_timestamped.transcribe")

    diag = {"calls": 0, "captured": 0}
    orig = wtt.round_confidence

    def patched(x):
        diag["calls"] += 1
        try:
            loc = sys._getframe(1).f_locals
            tw = loc.get("timestamped_word")
            wl = loc.get("word_logprobs")
            if tw is not None and wl is not None and len(wl) > 0:
                tw["token_logprobs"] = [float(v) for v in wl.detach().cpu().reshape(-1).tolist()]
                diag["captured"] += 1
        except Exception:
            pass
        return orig(x)

    wtt.round_confidence = patched
    return diag


# --------------------------------------------------------------------------- #
# Text / tagging helpers
# --------------------------------------------------------------------------- #
def normalise_word(w: str) -> str:
    return w.lower().strip(_PUNCT_STRIP)


def medical_lookup() -> tuple[set[str], list[tuple[str, ...]]]:
    singles: set[str] = set()
    multis: list[tuple[str, ...]] = []
    for term in MEDICAL_TERMS_RAW:
        toks = tuple(t.lower() for t in term.split())
        (singles.add(toks[0]) if len(toks) == 1 else multis.append(toks))
    return singles, multis


def extract_textgrid_intervals(tg_path: Path) -> list[str]:
    s = tg_path.read_text(encoding="utf-8", errors="ignore")
    out = []
    for t in re.findall(r'text\s*=\s*"(.*?)"', s):
        t = t.strip()
        if t and t.lower() not in {"sp", "sil"}:
            out.append(t)
    return out


def textgrid_duration_sec(tg_path: Path) -> float:
    s = tg_path.read_text(encoding="utf-8", errors="ignore")
    xs = [float(x) for x in re.findall(r"\bxmax\s*=\s*([0-9]+(?:\.[0-9]+)?)", s)]
    return max(xs) if xs else 0.0


def strip_primock_tags(text: str) -> str:
    text = re.sub(r"<UNSURE>.*?</UNSURE>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<UNIN\s*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<INAUDIBLE_SPEECH\s*/>", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def tag_reference_words(tg_path: Path) -> list[dict]:
    cleaned = strip_primock_tags(" ".join(extract_textgrid_intervals(tg_path)))
    words = [w for w in cleaned.split() if w]
    norms = [normalise_word(w) for w in words]
    singles, multis = medical_lookup()
    is_med = [False] * len(words)
    term_hit = [""] * len(words)
    for multi in multis:
        L = len(multi)
        for i in range(0, len(norms) - L + 1):
            if tuple(norms[i:i + L]) == multi:
                for j in range(i, i + L):
                    is_med[j] = True
                    term_hit[j] = " ".join(multi)
    for i, n in enumerate(norms):
        if n in singles and not is_med[i]:
            is_med[i] = True
            term_hit[i] = n
    return [
        {"ref_idx": i, "word": w, "norm": n, "is_medical": m, "med_term": t}
        for i, (w, n, m, t) in enumerate(zip(words, norms, is_med, term_hit))
    ]


# --------------------------------------------------------------------------- #
# Alignment (global Levenshtein with backtrace -> per-ref op + hyp index)
#
# Fix 2 (alignment misassignment): substitution cost is graded by character
# similarity instead of a flat 1. Rationale:
#   - similar words (metformin/melformin) become CHEAPER to pair than any
#     alternative, so near-misses are paired with their true counterpart;
#   - unrelated words (metformin/yes) cost MORE than delete+insert, so a
#     hallucinated span can no longer "absorb" a medical reference word as a
#     high-confidence substitution — it is scored as a deletion (no confidence
#     attached) plus an untracked insertion;
#   - exact matches still cost 0, so correctly transcribed regions are
#     guaranteed to align identically to the legacy aligner.
# Legacy unit-cost behaviour is available with graded=False.
# --------------------------------------------------------------------------- #
SIM_SUB_THRESHOLD = 0.34   # below this char similarity, words are "unrelated"
UNRELATED_SUB_COST = 2.2   # > del(1)+ins(1): unrelated sub loses to del+ins


def char_levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def word_similarity(a: str, b: str) -> float:
    """Normalised character similarity in [0, 1]; 1 means identical."""
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - char_levenshtein(a, b) / longest


@functools.lru_cache(maxsize=1_000_000)
def graded_sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    sim = word_similarity(a, b)
    # Similar words: cost in [0.5, ~0.83], always preferable to del+ins.
    # Unrelated words: dearer than del+ins so the sub is never chosen.
    return (1.0 - 0.5 * sim) if sim >= SIM_SUB_THRESHOLD else UNRELATED_SUB_COST


def align(
    ref_norms: list[str], hyp_norms: list[str], graded: bool = True
) -> dict[int, tuple[str, int | None]]:
    """Return {ref_idx: (op, hyp_idx|None)} for op in {match, sub, del}.

    graded=True (default) uses similarity-graded substitution costs (fix 2);
    graded=False reproduces the legacy flat unit-cost Levenshtein alignment.
    """
    m, n = len(ref_norms), len(hyp_norms)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    bt = [[""] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = float(i)
        bt[i][0] = "D"
    for j in range(1, n + 1):
        dp[0][j] = float(j)
        bt[0][j] = "I"
    for i in range(1, m + 1):
        rw = ref_norms[i - 1]
        for j in range(1, n + 1):
            hw = hyp_norms[j - 1]
            match = rw == hw
            if graded:
                sub = dp[i - 1][j - 1] + graded_sub_cost(rw, hw)
            else:
                sub = dp[i - 1][j - 1] + (0.0 if match else 1.0)
            dele = dp[i - 1][j] + 1.0
            ins = dp[i][j - 1] + 1.0
            best = min(sub, dele, ins)
            dp[i][j] = best
            if best == sub:
                bt[i][j] = "M" if match else "S"
            elif best == dele:
                bt[i][j] = "D"
            else:
                bt[i][j] = "I"
    mapping: dict[int, tuple[str, int | None]] = {}
    i, j = m, n
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in {"M", "S"}:
            mapping[i - 1] = ("match" if op == "M" else "sub", j - 1)
            i -= 1
            j -= 1
        elif op == "D":
            mapping[i - 1] = ("del", None)
            i -= 1
        elif op == "I":
            j -= 1
        else:
            if i > 0:
                i -= 1
            elif j > 0:
                j -= 1
    return mapping


# --------------------------------------------------------------------------- #
# Confidence arms from captured token logprobs
# --------------------------------------------------------------------------- #
def conf_arms(token_logprobs: list[float] | None) -> tuple[float | None, float | None, float | None]:
    if not token_logprobs:
        return None, None, None
    mean = sum(token_logprobs) / len(token_logprobs)
    return (
        round(math.exp(mean), 6),
        round(math.exp(token_logprobs[-1]), 6),
        round(math.exp(token_logprobs[0]), 6),
    )


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def select_top(limit_rank: int) -> list[dict]:
    rows = []
    for tg in sorted(TRANSCRIPTS.glob("*_patient.TextGrid")):
        consultation_id = tg.stem.replace("_patient", "")
        tagged = tag_reference_words(tg)
        mc = sum(1 for r in tagged if r["is_medical"])
        rows.append(
            {
                "consultation_id": consultation_id,
                "textgrid": tg,
                "audio_duration_min": round(textgrid_duration_sec(tg) / 60.0, 2),
                "mc_count": mc,
            }
        )
    rows.sort(key=lambda r: (-r["mc_count"], r["consultation_id"]))
    return rows[:limit_rank]


# --------------------------------------------------------------------------- #
# Hydration
# --------------------------------------------------------------------------- #
def ensure_audio(consultation_id: str) -> Path | None:
    wav = AUDIO_DIR / f"{consultation_id}_patient.wav"
    if wav.exists() and wav.stat().st_size > 100_000:
        return wav
    rel = f"audio/{consultation_id}_patient.wav"
    try:
        subprocess.run(
            ["git", "lfs", "pull", "--include", rel],
            cwd=str(PRIMOCK), check=True, capture_output=True, text=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"  [lfs] failed for {rel}: {e.stderr.strip()[:200]}")
        return None
    if wav.exists() and wav.stat().st_size > 100_000:
        return wav
    return None


# --------------------------------------------------------------------------- #
# Per-consultation pipeline
# --------------------------------------------------------------------------- #
def transcribe_consultation(model, whisper_ts, consultation_id: str, textgrid: Path) -> dict:
    import numpy as np
    import soundfile as sf

    out_dir = TIER1_DIR / consultation_id
    out_dir.mkdir(parents=True, exist_ok=True)
    join_csv = out_dir / "mc_join_table.csv"
    if join_csv.exists():
        return {"consultation_id": consultation_id, "status": "skipped", "join_csv": join_csv}

    wav = ensure_audio(consultation_id)
    if wav is None:
        return {"consultation_id": consultation_id, "status": "no_audio"}

    audio_np, sr = sf.read(str(wav), dtype="float32", always_2d=False)
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1).astype(np.float32)
    if sr != 16000:
        return {"consultation_id": consultation_id, "status": f"bad_sr_{sr}"}

    t0 = time.perf_counter()
    result = whisper_ts.transcribe(model, audio_np, language=LANGUAGE, verbose=False)
    tx_s = time.perf_counter() - t0

    # Flatten hypothesis words with three confidence arms.
    hyp_rows = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            tlp = w.get("token_logprobs")
            cm, cl, cf = conf_arms(tlp)
            hyp_rows.append(
                {
                    "hyp_idx": len(hyp_rows),
                    "word": w.get("text", ""),
                    "norm": normalise_word(w.get("text", "")),
                    "start": w.get("start"),
                    "n_subtokens": len(tlp) if tlp else 0,
                    "conf_mean": cm,
                    "conf_last": cl,
                    "conf_first": cf,
                    "lib_confidence": w.get("confidence"),
                }
            )

    with (out_dir / "word_confidence.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(
            f,
            fieldnames=["hyp_idx", "word", "norm", "start", "n_subtokens",
                        "conf_mean", "conf_last", "conf_first", "lib_confidence"],
        )
        wr.writeheader()
        wr.writerows(hyp_rows)

    # Reference tag + align.
    ref_rows = tag_reference_words(textgrid)
    with (out_dir / "reference_tagged.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["ref_idx", "word", "norm", "is_medical", "med_term"])
        wr.writeheader()
        for r in ref_rows:
            wr.writerow({**r, "is_medical": "true" if r["is_medical"] else "false"})

    ref_norms = [r["norm"] for r in ref_rows]
    hyp_norms = [h["norm"] for h in hyp_rows]
    mapping = align(ref_norms, hyp_norms)

    join_rows = []
    for r in ref_rows:
        if not r["is_medical"]:
            continue
        op, hidx = mapping.get(r["ref_idx"], ("del", None))
        if hidx is not None:
            h = hyp_rows[hidx]
            is_correct = h["norm"] == r["norm"]
            join_rows.append(
                {
                    "consultation_id": consultation_id,
                    "reference_word": r["word"],
                    "hypothesis_word": h["word"],
                    "is_correct": "true" if is_correct else "false",
                    "conf_mean": h["conf_mean"],
                    "conf_last": h["conf_last"],
                    "conf_first": h["conf_first"],
                    "alignment_type": op,
                    "med_term": r["med_term"],
                }
            )
        else:
            join_rows.append(
                {
                    "consultation_id": consultation_id,
                    "reference_word": r["word"],
                    "hypothesis_word": "",
                    "is_correct": "false",
                    "conf_mean": "",
                    "conf_last": "",
                    "conf_first": "",
                    "alignment_type": "del",
                    "med_term": r["med_term"],
                }
            )

    with join_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(
            f,
            fieldnames=["consultation_id", "reference_word", "hypothesis_word",
                        "is_correct", "conf_mean", "conf_last", "conf_first",
                        "alignment_type", "med_term"],
        )
        wr.writeheader()
        wr.writerows(join_rows)

    n_multi = sum(1 for h in hyp_rows if h["n_subtokens"] >= 2)
    n_distinct = sum(
        1 for h in hyp_rows
        if h["conf_first"] is not None and h["conf_first"] != h["conf_last"]
    )
    return {
        "consultation_id": consultation_id,
        "status": "ok",
        "join_csv": join_csv,
        "tx_s": tx_s,
        "n_hyp_words": len(hyp_rows),
        "n_multitoken": n_multi,
        "n_first_ne_last": n_distinct,
        "n_med_rows": len(join_rows),
    }


# --------------------------------------------------------------------------- #
# Master + stats
# --------------------------------------------------------------------------- #
def build_master(processed_ids: list[str]) -> Path:
    master = TIER1_DIR / "mc_join_master.csv"
    fields = ["consultation_id", "reference_word", "hypothesis_word", "is_correct",
              "conf_mean", "conf_last", "conf_first", "alignment_type"]
    with master.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for cid in processed_ids:
            jc = TIER1_DIR / cid / "mc_join_table.csv"
            if not jc.exists():
                continue
            with jc.open("r", newline="", encoding="utf-8") as g:
                for row in csv.DictReader(g):
                    wr.writerow({k: row.get(k, "") for k in fields})
    return master


def load_master(master: Path) -> list[dict]:
    with master.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stats_block(master_rows: list[dict]) -> list[str]:
    import numpy as np
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_auc_score

    out: list[str] = []

    def emit(s: str = ""):
        out.append(s)

    rng = np.random.default_rng(42)
    arms = ["conf_mean", "conf_last", "conf_first"]

    emit("=== Step 4 — AUROC + bootstrap 95% CI + Mann-Whitney U ===")
    emit("(scored over medical-concept rows that have a hypothesis confidence)")
    emit("")
    emit("  Arm        | AUROC  | 95% CI          | Mann-Whitney U p")
    emit("  -----------+--------+-----------------+-----------------")
    for arm in arms:
        labels, scores = [], []
        for r in master_rows:
            v = r.get(arm, "")
            if v == "" or v is None:
                continue
            labels.append(1 if r["is_correct"] == "true" else 0)
            scores.append(float(v))
        labels = np.array(labels)
        scores = np.array(scores)
        if len(labels) == 0 or len(set(labels.tolist())) < 2:
            emit(f"  {arm:<10s} | n/a    | n/a             | n/a   "
                 f"(N={len(labels)}, single-class or empty)")
            continue
        auroc = roc_auc_score(labels, scores)
        boots = []
        idx = np.arange(len(labels))
        for _ in range(1000):
            samp = rng.choice(idx, size=len(idx), replace=True)
            ls, ss = labels[samp], scores[samp]
            if len(set(ls.tolist())) < 2:
                continue
            boots.append(roc_auc_score(ls, ss))
        if boots:
            lo, hi = np.percentile(boots, [2.5, 97.5])
            ci = f"[{lo:.3f}, {hi:.3f}]"
        else:
            ci = "[n/a, n/a]"
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        try:
            _, p = mannwhitneyu(pos, neg, alternative="two-sided")
            pstr = f"p={p:.3f}"
        except ValueError:
            pstr = "p=n/a"
        emit(f"  {arm:<10s} | {auroc:.3f}  | {ci:<15s} | {pstr}  (N={len(labels)})")
    emit("")
    return out


def artefact_block(master_rows: list[dict]) -> list[str]:
    out: list[str] = []
    types = ["match", "sub", "del", "ins"]
    counts = {t: 0 for t in types}
    for r in master_rows:
        at = r.get("alignment_type", "")
        if at in counts:
            counts[at] += 1
    total = sum(counts.values()) or 1
    desc = {
        "match": "correct alignment",
        "sub": "substitution",
        "del": "deletion (reference word missing in hypothesis)",
        "ins": "insertion (spurious hypothesis word)",
    }
    out.append("=== Step 5 — Mapping artefact rate (per medical concept) ===")
    for t in types:
        c = counts[t]
        out.append(f"  {t:<6s}: {c} ({100.0*c/total:.1f}%)   <- {desc[t]}")
    out.append("  note: rows are keyed on reference medical concepts, so 'ins' "
               "(spurious hyp word with no reference) cannot occur here.")
    out.append("")
    return out


def quadrant_block(master_rows: list[dict]) -> list[str]:
    out: list[str] = []
    out.append("=== Step 6 — Qualitative 2x2 (conf_mean threshold 0.8 / 0.4) ===")

    def rows_for(pred):
        res = []
        for r in master_rows:
            v = r.get("conf_mean", "")
            if v == "" or v is None:
                continue
            cm = float(v)
            correct = r["is_correct"] == "true"
            if pred(cm, correct):
                res.append((r["reference_word"], r["hypothesis_word"], cm, r["consultation_id"]))
        return res

    quadrants = [
        ("High confidence + correct   (conf_mean > 0.8, is_correct=True)",
         lambda cm, c: cm > 0.8 and c),
        ("High confidence + incorrect (conf_mean > 0.8, is_correct=False)  <- dangerous",
         lambda cm, c: cm > 0.8 and not c),
        ("Low confidence + correct    (conf_mean < 0.4, is_correct=True)",
         lambda cm, c: cm < 0.4 and c),
        ("Low confidence + incorrect  (conf_mean < 0.4, is_correct=False)",
         lambda cm, c: cm < 0.4 and not c),
    ]
    for title, pred in quadrants:
        out.append("")
        out.append(f"  {title}")
        examples = rows_for(pred)[:2]
        if not examples:
            out.append("    (no examples)")
        for ref, hyp, cm, cid in examples:
            out.append(f"    ref={ref!r:<18} hyp={hyp!r:<18} conf_mean={cm:.3f}  {cid}")
    out.append("")
    return out


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top", type=int, default=5, help="rank depth for selection")
    ap.add_argument("--limit", type=int, default=2,
                    help="how many of the top-ranked to actually transcribe (smoke=2)")
    args = ap.parse_args()

    TIER1_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1 — Consultation selection (text only) ===")
    top = select_top(args.top)
    print(f"  {'consultation_id':<22} {'audio_duration_min':>18} {'mc_count':>9}")
    for r in top:
        print(f"  {r['consultation_id']:<22} {r['audio_duration_min']:>18.2f} {r['mc_count']:>9}")
    print()

    to_run = top[: args.limit]
    print(f"=== Step 2 — Transcribe (reuse loaded model); running {len(to_run)} of top {args.top} ===")

    diag = install_logprob_capture()
    import whisper_timestamped as whisper_ts
    print(f"  loading {MODEL_NAME} on {DEVICE} (cached at {MODEL_CACHE}) ...")
    t0 = time.perf_counter()
    model = whisper_ts.load_model(MODEL_NAME, device=DEVICE, download_root=str(MODEL_CACHE))
    print(f"  model loaded in {time.perf_counter()-t0:.1f}s")

    processed_ids = []
    for r in to_run:
        cid = r["consultation_id"]
        print(f"  -> {cid} ...", flush=True)
        info = transcribe_consultation(model, whisper_ts, cid, r["textgrid"])
        if info["status"] == "ok":
            processed_ids.append(cid)
            print(f"     done: tx={info['tx_s']:.1f}s  hyp_words={info['n_hyp_words']}  "
                  f"multitoken={info['n_multitoken']}  first!=last={info['n_first_ne_last']}  "
                  f"med_rows={info['n_med_rows']}")
        elif info["status"] == "skipped":
            processed_ids.append(cid)
            print("     skipped (mc_join_table.csv already exists)")
        else:
            print(f"     FAILED: {info['status']}")
    print(f"  patch diag: round_confidence calls={diag['calls']} captured_words={diag['captured']}")
    print()

    print("=== Step 3 — Master join table ===")
    master = build_master(processed_ids)
    master_rows = load_master(master)
    print(f"  wrote {master} ({len(master_rows)} medical-concept rows)")
    print()

    report: list[str] = []
    report += stats_block(master_rows)
    report += artefact_block(master_rows)
    report += quadrant_block(master_rows)

    text = "\n".join(report)
    print(text)
    (TIER1_DIR / "tier1_results.txt").write_text(text + "\n", encoding="utf-8")
    print(f"[saved] {TIER1_DIR / 'tier1_results.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
