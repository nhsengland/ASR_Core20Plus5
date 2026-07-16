# Similarity-graded alignment (fix 2 record)

## Problem

The Q1 join table pairs each medical reference word with a hypothesis word via
global word-level Levenshtein alignment (`tier1_analysis.align`) with **flat
unit costs**: every substitution costs 1 regardless of what is being paired.
Inside any error region (hallucination trails, VAD chunk boundaries, filler
words) many alignment paths are equally cheap, and the backtrace tie-break
picks one arbitrarily. Two failure patterns corrupt the confidence analysis:

| Pattern | Example | Effect on join table |
|---------|---------|----------------------|
| (a) Recoverable misassignment | `prescription` paired with `across` while `prescription` sits one position away | `is_correct=false` with the **wrong word's** confidence attached |
| (b) Hallucination-absorbed deletion | `Metformin` paired with hallucinated `Yes.` (conf 0.98) | a deletion mis-scored as a high-confidence substitution |

Both inject high-confidence-incorrect rows, systematically **deflating** the
AUROC of confidence vs medical-word correctness.

## Fix

`tier1_analysis.align(ref, hyp, graded=True)` (now the default; `graded=False`
reproduces legacy). Only the substitution cost changes:

- exact match: 0 (unchanged — correctly transcribed regions cannot move)
- similar words (char similarity >= 0.34): cost `1 - 0.5*sim` in [0.5, 0.83]
  — cheaper than any alternative, so near-misses (`metformin`/`melformin`)
  pair with their true counterpart and keep confidence attached
- unrelated words (similarity < 0.34): cost 2.2 > del+ins (2.0) — the sub is
  never chosen; the word is scored as a **deletion with no confidence**

Insertion/deletion costs, DP monotonicity (order preservation) and the
positional penalty are unchanged, so "index matters but not strictly" is
preserved exactly as before.

## Files

| File | Change |
|------|--------|
| `tier1_analysis.py` | `char_levenshtein`, `word_similarity`, `graded_sub_cost` (lru-cached); `align(..., graded=True)` default. `run_q1_pipeline.align_ref_hyp` and `scripts/retag_rejoin_segment_ner.py` pick this up automatically. |
| `scripts/rejoin_simcost_alignment.py` | **New.** Re-join frozen run data (reads `reference_tagged.csv` + `word_confidence.csv`, no re-transcription); writes `mc_join_table_simcost.csv` next to originals (never overwrites) + `simcost_rejoin_comparison.json` with legacy-vs-graded op counts, resolved subs, and a match-regression counter that must be 0. |
| `scripts/test_simcost_alignment.py` | **New.** Dependency-free unit checks (6 cases, all pass). |

Diagnostic scripts (`mc_alignment_audit.py`, `alignment_misassignment_bound.py`)
intentionally keep the legacy unit-cost copy — they measure the *old* behaviour.

## Validation so far (local data)

- Unit checks: 6/6 pass (`scripts/test_simcost_alignment.py`), including:
  exact-word recovery next to a distractor, unrelated-sub→del, near-miss stays
  sub, identical-to-legacy on clean text, zero match regressions, repeated
  words pair in order.
- Pre-VAD `logs/primock57_tier1` (hallucination-trail run): all 17 legacy
  "high-confidence substitutions" (`Metformin`→`Yes.` etc.) correctly become
  deletions; 0 match regressions.
- Post-VAD `results/m2/postVAD_2026-06-10`: output identical to legacy row by
  row; the genuine near-miss `Metformin`→`melformin` (conf_mean 0.64) stays a
  substitution with confidence attached.

## To run on the AWS Q1 run (frozen data, isolated delta)

```bash
python scripts/rejoin_simcost_alignment.py --run-dir results/q1/<run>/<ts>

# fix-3 (segment-retagged) population:
python scripts/rejoin_simcost_alignment.py --run-dir results/q1/<run>/<ts> \
    --ref-name reference_tagged_segment.csv \
    --out-name mc_join_table_segment_simcost.csv

# AUROC on the new join tables without touching original results:
python analyse_q1.py --run_dir results/q1/<run>/<ts> \
    --join_glob '**/mc_join_table_simcost.csv' --out_suffix _simcost
```

Report the fix-2 delta on its own — do not mix with fix 1 (metric change) or
fix 3 (population change).
