#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
import re
import string
from pathlib import Path

import numpy as np
import soundfile as sf
import whisper_timestamped as whisper_ts

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "results" / "m2" / "postVAD_2026-06-10"
PRE_ROOT = ROOT / "logs" / "primock57_tier1"
TRANSCRIPTS = ROOT / "logs" / "primock57_smoke_test" / "primock57" / "transcripts"
AUDIO_POST = OUT_ROOT / "audio"
DATE = "2026-06-10"

MODEL_NAME = "large-v3"
LANGUAGE = "en"
DEVICE = "cpu"

CONSULTATIONS = ["day2_consultation09", "day1_consultation14"]

MEDICAL_TERMS_RAW = [
    "diabetes",
    "blood pressure",
    "metformin",
    "losartan",
    "amlodipine",
    "hypertension",
    "medication",
    "condition",
    "prescription",
    "dose",
    "tablet",
    "mg",
]

SETTINGS_HEADER = (
    "combo=VAD(filter,threshold=0.3)+whisper("
    "condition_on_previous_text=False,"
    "no_speech_threshold=0.6,"
    "compression_ratio_threshold=2.4,"
    "logprob_threshold=-1.0,"
    "temperature=0)"
)
TIMESTAMP_HEADER = (
    "NOTE: word start timestamps are relative to VAD-filtered concatenated audio, "
    "not original wall-clock timeline."
)

_PUNCT = string.punctuation


def normalise_word(w: str) -> str:
    return w.lower().strip(_PUNCT)


def esc(s: str) -> str:
    return s.replace("|", r"\|")


def strip_primock_tags(text: str) -> str:
    text = re.sub(r"<UNSURE>.*?</UNSURE>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<UNIN\s*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<INAUDIBLE_SPEECH\s*/>", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def extract_textgrid_intervals(tg_path: Path) -> list[dict]:
    s = tg_path.read_text(encoding="utf-8", errors="ignore")
    out = []
    for m in re.finditer(
        r"xmin\s*=\s*([0-9.]+)\s*\n\s*xmax\s*=\s*([0-9.]+)\s*\n\s*text\s*=\s*\"(.*?)\"",
        s,
        flags=re.DOTALL,
    ):
        xmin = float(m.group(1))
        xmax = float(m.group(2))
        text = m.group(3).strip()
        if not text:
            continue
        out.append({"start": xmin, "end": xmax, "text": text})
    return out


def tag_reference_words(tg_path: Path) -> list[dict]:
    intervals = extract_textgrid_intervals(tg_path)
    cleaned = strip_primock_tags(" ".join(i["text"] for i in intervals))
    words = [w for w in cleaned.split() if w]
    norms = [normalise_word(w) for w in words]
    singles, multis = medical_lookup()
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
        {"ref_idx": i, "word": w, "norm": n, "is_medical": m, "med_term": t}
        for i, (w, n, m, t) in enumerate(zip(words, norms, is_med, med_hit))
    ]


def medical_lookup() -> tuple[set[str], list[tuple[str, ...]]]:
    singles: set[str] = set()
    multis: list[tuple[str, ...]] = []
    for term in MEDICAL_TERMS_RAW:
        toks = tuple(t.lower() for t in term.split())
        (singles.add(toks[0]) if len(toks) == 1 else multis.append(toks))
    return singles, multis


def align(ref_norms: list[str], hyp_norms: list[str]) -> dict[int, tuple[str, int | None]]:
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


def edit_distance_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    m, n = len(ref), len(hyp)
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
            sub = dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1)
            dele = dp[i - 1][j] + 1
            ins = dp[i][j - 1] + 1
            best = min(sub, dele, ins)
            dp[i][j] = best
            if best == sub:
                bt[i][j] = "M" if ref[i - 1] == hyp[j - 1] else "S"
            elif best == dele:
                bt[i][j] = "D"
            else:
                bt[i][j] = "I"
    s = d = i_ops = 0
    i, j = m, n
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == "S":
            s += 1
            i -= 1
            j -= 1
        elif op == "D":
            d += 1
            i -= 1
        elif op == "I":
            i_ops += 1
            j -= 1
        else:
            i -= 1
            j -= 1
    return s, d, i_ops


def wer(ref_words: list[str], hyp_words: list[str]) -> float:
    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0
    s, d, i_ops = edit_distance_ops(ref_words, hyp_words)
    return (s + d + i_ops) / len(ref_words)


def find_repeat_metrics(norms: list[str], min_n: int = 2, min_repeats: int = 5) -> dict:
    L = len(norms)
    best_words = 0
    best_start = None
    best_pat = None
    patterns: set[tuple[str, ...]] = set()
    max_n = min(10, L // min_repeats) if L >= min_n * min_repeats else 0
    for n in range(min_n, max_n + 1):
        for i in range(0, L - n * min_repeats + 1):
            pat = tuple(norms[i : i + n])
            k = 1
            while i + (k + 1) * n <= L and tuple(norms[i + k * n : i + (k + 1) * n]) == pat:
                k += 1
            if k >= min_repeats:
                patterns.add(pat)
                words = k * n
                if words > best_words:
                    best_words = words
                    best_start = i
                    best_pat = pat
    return {
        "longest_run_length": best_words,
        "n_distinct_repeats": len(patterns),
        "trail_start_idx": best_start,
        "pattern": " ".join(best_pat) if best_pat else "",
    }


def conf_arms(token_logprobs: list[float] | None) -> tuple[float | None, float | None, float | None]:
    if not token_logprobs:
        return None, None, None
    mean = sum(token_logprobs) / len(token_logprobs)
    return (
        round(math.exp(mean), 6),
        round(math.exp(token_logprobs[-1]), 6),
        round(math.exp(token_logprobs[0]), 6),
    )


def install_logprob_capture() -> dict:
    import importlib
    import sys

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


def load_pre_word_norms(cid: str) -> list[str]:
    path = PRE_ROOT / cid / "word_confidence.csv"
    out = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(row["norm"])
    return out


def write_csv_with_headers(path: Path, headers: list[str], fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        for h in headers:
            f.write(f"# {h}\n")
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def read_csv_skip_comments(path: Path) -> list[dict]:
    rows = []
    with path.open("r", newline="", encoding="utf-8") as f:
        filtered = [line for line in f if not line.startswith("#")]
    reader = csv.DictReader(filtered)
    for row in reader:
        rows.append(row)
    return rows


def words_to_phrases(words: list[str]) -> list[str]:
    phrases: list[str] = []
    buf: list[str] = []
    for w in words:
        buf.append(w)
        s = w.rstrip()
        if s.endswith(( "...",)):  # no-op placeholder
            pass
        if s.endswith("...") or s.endswith("?") or s.endswith("!") or (s.endswith(".") and not s.endswith("...")):
            phrases.append(" ".join(buf))
            buf = []
    if buf:
        phrases.append(" ".join(buf))
    return phrases


def norm_phrase(text: str) -> str:
    text = strip_primock_tags(text).lower()
    text = re.sub(rf"[{re.escape(_PUNCT)}]", "", text)
    return re.sub(r"\s+", " ", text).strip()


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
    pairs = []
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
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    per_out = {cid: (OUT_ROOT / cid) for cid in CONSULTATIONS}
    for d in per_out.values():
        d.mkdir(parents=True, exist_ok=True)

    pre_metrics = {}
    pre_texts = {}
    pre_ref_words = {}
    pre_hyp_words = {}
    pre_join_rows = []

    for cid in CONSULTATIONS:
        pre_norms = load_pre_word_norms(cid)
        pre_metrics[cid] = find_repeat_metrics(pre_norms)
        pre_wrows = read_csv_skip_comments(PRE_ROOT / cid / "word_confidence.csv")
        pre_hyp_words[cid] = [r["norm"] for r in pre_wrows]
        tg = TRANSCRIPTS / f"{cid}_patient.TextGrid"
        ref_rows = tag_reference_words(tg)
        pre_ref_words[cid] = [r["norm"] for r in ref_rows]
        pre_texts[cid] = " ".join(r["word"] for r in pre_wrows)
        pre_join_rows += read_csv_skip_comments(PRE_ROOT / cid / "mc_join_table.csv")

    diag = install_logprob_capture()
    print("[2B] loading model...")
    model = whisper_ts.load_model(MODEL_NAME, device=DEVICE, download_root=str(ROOT / ".whisper_cache"))
    print("[2B] model loaded")

    post_metrics = {}
    post_hyp_words = {}
    post_ref_words = {}
    post_join_rows_all = []
    settings = {
        "language": LANGUAGE,
        "verbose": False,
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.6,
        "compression_ratio_threshold": 2.4,
        "logprob_threshold": -1.0,
        "temperature": 0,
    }

    for cid in CONSULTATIONS:
        wav = AUDIO_POST / f"{cid}_patient_vad.wav"
        tg = TRANSCRIPTS / f"{cid}_patient.TextGrid"
        out_dir = per_out[cid]
        print(f"[2B] transcribing {cid} ...")

        audio_np, sr = sf.read(str(wav), dtype="float32", always_2d=False)
        if audio_np.ndim > 1:
            audio_np = audio_np.mean(axis=1).astype(np.float32)
        if sr != 16000:
            raise RuntimeError(f"{cid} expected 16kHz, got {sr}")

        result = whisper_ts.transcribe(model, audio_np, **settings)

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

        word_csv = out_dir / "word_confidence_post.csv"
        write_csv_with_headers(
            word_csv,
            [SETTINGS_HEADER, TIMESTAMP_HEADER],
            ["hyp_idx", "word", "norm", "start", "n_subtokens", "conf_mean", "conf_last", "conf_first", "lib_confidence"],
            hyp_rows,
        )

        ref_rows = tag_reference_words(tg)
        ref_norms = [r["norm"] for r in ref_rows]
        hyp_norms = [r["norm"] for r in hyp_rows]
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
                        "consultation_id": cid,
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
                        "consultation_id": cid,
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

        join_csv = out_dir / "mc_join_table_post.csv"
        write_csv_with_headers(
            join_csv,
            [SETTINGS_HEADER, TIMESTAMP_HEADER],
            [
                "consultation_id",
                "reference_word",
                "hypothesis_word",
                "is_correct",
                "conf_mean",
                "conf_last",
                "conf_first",
                "alignment_type",
                "med_term",
            ],
            join_rows,
        )
        post_join_rows_all += join_rows
        post_hyp_words[cid] = hyp_norms
        post_ref_words[cid] = ref_norms
        post_metrics[cid] = find_repeat_metrics(hyp_norms)

        # Keep a plain transcript file for quick inspection
        (out_dir / "model_transcript_post.txt").write_text(
            " ".join(r["word"] for r in hyp_rows) + "\n", encoding="utf-8"
        )

        if len(hyp_rows) == 0:
            print(f"[2B] WARNING: empty transcript after VAD for {cid}")
        else:
            print(f"[2B] {cid}: hyp_words={len(hyp_rows)}")

    # 2C-1 Hallucination diff table
    dur_pre = {}
    dur_post = {}
    for cid in CONSULTATIONS:
        y0, sr0 = sf.read(
            str(ROOT / "logs" / "primock57_smoke_test" / "primock57" / "audio" / f"{cid}_patient.wav"),
            dtype="float32",
            always_2d=False,
        )
        y1, sr1 = sf.read(str(AUDIO_POST / f"{cid}_patient_vad.wav"), dtype="float32", always_2d=False)
        dur_pre[cid] = (y0.shape[0] if getattr(y0, "ndim", 1) > 1 else len(y0)) / sr0
        dur_post[cid] = (y1.shape[0] if getattr(y1, "ndim", 1) > 1 else len(y1)) / sr1

    hall_md = OUT_ROOT / f"hallucination_diff_{DATE}.md"
    hall_text = "\n".join(
        [
            f"# Hallucination Diff ({SETTINGS_HEADER})",
            "",
            "| Metric | day2_09 pre | day2_09 post | day1_14 pre | day1_14 post |",
            "|--------|-------------|--------------|-------------|--------------|",
            f"| Yes./repeat trail length | {pre_metrics['day2_consultation09']['longest_run_length']} | {post_metrics['day2_consultation09']['longest_run_length']} | {pre_metrics['day1_consultation14']['longest_run_length']} | {post_metrics['day1_consultation14']['longest_run_length']} |",
            f"| Trail start (hyp_idx) | {pre_metrics['day2_consultation09']['trail_start_idx']} | {post_metrics['day2_consultation09']['trail_start_idx']} | {pre_metrics['day1_consultation14']['trail_start_idx']} | {post_metrics['day1_consultation14']['trail_start_idx']} |",
            f"| n_distinct_repeats | {pre_metrics['day2_consultation09']['n_distinct_repeats']} | {post_metrics['day2_consultation09']['n_distinct_repeats']} | {pre_metrics['day1_consultation14']['n_distinct_repeats']} | {post_metrics['day1_consultation14']['n_distinct_repeats']} |",
            f"| Audio duration (s) | {dur_pre['day2_consultation09']:.3f} | {dur_post['day2_consultation09']:.3f} | {dur_pre['day1_consultation14']:.3f} | {dur_post['day1_consultation14']:.3f} |",
            "",
        ]
    )
    hall_md.write_text(hall_text, encoding="utf-8")

    # 2C-2 WER / mock MC-WER table
    wer_md = OUT_ROOT / f"wer_mcwer_diff_{DATE}.md"
    wer_lines = [f"# WER / mock-tagger MC-WER Diff ({SETTINGS_HEADER})", ""]
    wer_lines += [
        "| Consultation | WER pre | WER post | MC-WER pre (mock) | MC-WER post (mock) |",
        "|--------------|---------|----------|---------------------|----------------------|",
    ]
    singles, multis = medical_lookup()
    for cid in CONSULTATIONS:
        ref = pre_ref_words[cid]
        hyp_pre = pre_hyp_words[cid]
        hyp_post = post_hyp_words[cid]
        w_pre = wer(ref, hyp_pre)
        w_post = wer(ref, hyp_post)

        def med_only(words: list[str]) -> list[str]:
            out = []
            for w in words:
                n = normalise_word(w)
                if n in singles:
                    out.append(n)
            # include multi-token terms via raw token sequence match by simple add
            return out

        mc_ref = med_only(ref)
        mc_pre = med_only(hyp_pre)
        mc_post = med_only(hyp_post)
        mcw_pre = wer(mc_ref, mc_pre)
        mcw_post = wer(mc_ref, mc_post)
        wer_lines.append(f"| {cid} | {w_pre:.3f} | {w_post:.3f} | {mcw_pre:.3f} | {mcw_post:.3f} |")
    wer_lines.append("")
    wer_md.write_text("\n".join(wer_lines), encoding="utf-8")

    # 2C-3 day2 post-VAD side-by-side (three-phase)
    cid = "day2_consultation09"
    day2_words = read_csv_skip_comments(per_out[cid] / "word_confidence_post.csv")
    hyp_words = [r["word"] for r in day2_words]
    hyp_norms = [r["norm"] for r in day2_words]
    post_rep = find_repeat_metrics(hyp_norms)
    yes_start = post_rep["trail_start_idx"] if post_rep["trail_start_idx"] is not None else len(hyp_words)
    hyp_prefix = hyp_words[:yes_start]
    hyp_prefix_phrases = words_to_phrases(hyp_prefix)
    ref_intervals = extract_textgrid_intervals(TRANSCRIPTS / f"{cid}_patient.TextGrid")
    ref_texts = [i["text"] for i in ref_intervals]
    pairs = align_phrases(ref_texts, hyp_prefix_phrases)
    tingling_ref = next(
        (p for p in ref_intervals if "tingling" in p["text"].lower() and "face" in p["text"].lower()),
        ref_intervals[-1],
    )
    met_ref = next((p for p in ref_intervals if "metformin" in p["text"].lower()), ref_intervals[-1])

    side_md = OUT_ROOT / f"day2_consultation09_post_vad_side_by_side_{DATE}.md"
    lines = [
        f"# day2_consultation09 post-VAD side-by-side ({SETTINGS_HEADER})",
        "",
        f"> {TIMESTAMP_HEADER}",
        "",
        "## Phase 1 — early consult (phrase alignment on pre-trail hypothesis)",
        "",
        "| Ref time | Reference (TextGrid) | Hypothesis (Whisper post-VAD) |",
        "|----------|----------------------|-------------------------------|",
    ]
    phase_rows = []
    for ri, hi in pairs:
        if ri is None or hi is None:
            continue
        ref = ref_intervals[ri]
        if ref["start"] >= tingling_ref["start"]:
            continue
        phase_rows.append((ref, hyp_prefix_phrases[hi]))
    for ref, hyp in phase_rows[:12]:
        lines.append(f"| {ref['start']:.1f}s–{ref['end']:.1f}s | {esc(ref['text'])} | {esc(hyp)} |")

    lines += [
        "",
        "## Phase 2 — divergence point",
        "",
        "| Ref time | Reference (TextGrid) | Hypothesis | Notes |",
        "|----------|----------------------|------------|-------|",
        f"| {tingling_ref['start']:.1f}s–{tingling_ref['end']:.1f}s | {esc(tingling_ref['text'])} | {esc(' '.join(hyp_words[max(0, yes_start-12):yes_start]))} | Last substantive region before repeat trail |",
        f"| {tingling_ref['end']:.1f}s–{ref_intervals[-1]['end']:.1f}s | *(remaining reference interval set)* | {esc(' '.join(hyp_words[yes_start:yes_start+30]))} ... | Post-VAD repeat-run length={post_rep['longest_run_length']} |",
        "",
        "## Phase 3 — medical concept rows",
        "",
        "| Ref time | Reference (TextGrid) | Hypothesis (word-align) |",
        "|----------|----------------------|-------------------------|",
        f"| {met_ref['start']:.1f}s–{met_ref['end']:.1f}s | {esc(met_ref['text'])} | See `day2_consultation09/mc_join_table_post.csv` for post-VAD aligned output |",
        "",
    ]
    side_md.write_text("\n".join(lines), encoding="utf-8")

    # 2C-4 Confidence diff on medical concepts
    def conf_summary(rows: list[dict]) -> dict:
        sub_rows = [r for r in rows if r.get("alignment_type") == "sub"]
        high_conf_wrong = 0
        confs = []
        for r in sub_rows:
            v = r.get("conf_mean")
            if v in ("", None):
                continue
            fv = float(v)
            confs.append(fv)
            if r.get("is_correct", "false") == "false" and fv > 0.9:
                high_conf_wrong += 1
        return {
            "n_high_conf_wrong": high_conf_wrong,
            "mean_sub_conf": (sum(confs) / len(confs)) if confs else 0.0,
            "n_sub": len(sub_rows),
        }

    c_pre = conf_summary(pre_join_rows)
    c_post = conf_summary(post_join_rows_all)
    conf_md = OUT_ROOT / f"confidence_diff_medical_{DATE}.md"
    conf_text = "\n".join(
        [
            f"# Confidence Diff on Medical Concepts ({SETTINGS_HEADER})",
            "",
            "| Metric | Pre-VAD | Post-VAD |",
            "|--------|---------|----------|",
            f"| n high-conf-wrong (sub, conf>0.9) | {c_pre['n_high_conf_wrong']} | {c_post['n_high_conf_wrong']} |",
            f"| mean conf on substitution rows | {c_pre['mean_sub_conf']:.3f} | {c_post['mean_sub_conf']:.3f} |",
            f"| n medical concepts aligned as sub | {c_pre['n_sub']} | {c_post['n_sub']} |",
            "",
        ]
    )
    conf_md.write_text(conf_text, encoding="utf-8")

    print(f"[2B] patch diag calls={diag['calls']} captured={diag['captured']}")
    print("[2C] wrote:", hall_md)
    print("[2C] wrote:", wer_md)
    print("[2C] wrote:", side_md)
    print("[2C] wrote:", conf_md)

    print("\n=== FINAL STDOUT SNAPSHOT ===")
    print(
        f"day2 pre/post run={pre_metrics['day2_consultation09']['longest_run_length']}/"
        f"{post_metrics['day2_consultation09']['longest_run_length']}, "
        f"start={pre_metrics['day2_consultation09']['trail_start_idx']}/"
        f"{post_metrics['day2_consultation09']['trail_start_idx']}"
    )
    print(
        f"day1 pre/post run={pre_metrics['day1_consultation14']['longest_run_length']}/"
        f"{post_metrics['day1_consultation14']['longest_run_length']}, "
        f"start={pre_metrics['day1_consultation14']['trail_start_idx']}/"
        f"{post_metrics['day1_consultation14']['trail_start_idx']}"
    )
    print(
        f"high_conf_wrong pre/post={c_pre['n_high_conf_wrong']}/{c_post['n_high_conf_wrong']}, "
        f"mean_sub_conf pre/post={c_pre['mean_sub_conf']:.3f}/{c_post['mean_sub_conf']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

