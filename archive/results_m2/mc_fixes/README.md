# MC fixes — integrated pipeline smoke + later checks

This folder is the **clean results root** for the fixed Q1 pipeline. Code stays
in the repo (on top of OG Wing); only outputs land here.

## What is already in the live pipeline

| Fix | Where | Status |
|-----|-------|--------|
| 1 Asymmetric MC-WER tokens | `run_q1_pipeline.extract_symmetric_mc_term_strings` + `calc_mc_wer` | In pipeline (symmetric entity terms both sides) |
| 2 Alignment misassignment | `tier1_analysis.align(..., graded=True)` default | In pipeline (unit tests 6/6) |
| 3 Junk concepts | `dataset_prepare/medical_ner.py` + `tag_reference_umls` | In pipeline for **join table** (TextGrid segments) |

Known fluency caveat (do not ignore on full re-run): `compute_wer_summary`'s
UMLS path still calls `get_medical_term_stats` on **already-flattened** norm
strings. Sentence-split then often yields one segment → MC-WER scoring can
still see flat-ish NER. The join / AUROC population uses true TextGrid
segments. Prefer word-level join metrics + segment retag comparison for claims.

## Small sample (doctor) — run first

```bash
# From repo root, on AWS/Linux with scispaCy + UMLS + whisper-timestamped:
python run_q1_pipeline.py \
  --consultations_csv results/mc_fixes/smoke4_doctor/consultations.csv \
  --out_dir results/mc_fixes/smoke4_doctor \
  --tagger umls \
  --device cuda   # or cpu

# Confidence ↔ subtoken wiring (offline, after run):
python scripts/audit_word_confidence.py --mode csv \
  --run-dir results/mc_fixes/smoke4_doctor/<timestamp> --n 25

# Live logprob dump on 30 s of day1 (trust the monkey-patch):
python scripts/audit_word_confidence.py --mode live \
  --audio logs/primock57_smoke_test/primock57/audio/day1_consultation01_doctor.wav \
  --max-sec 30 --device cuda
```

Consultations: `day1_consultation01`, `day4_consultation06`,
`day2_consultation09`, `day5_consultation02` (doctor channel).

## Later checks (your list)

1. **MC before vs after fix 3** (same hyp, retag only)  
   `scripts/retag_rejoin_segment_ner.py --run-dir <old_run> --channel doctor`  
   Compare `reference_tagged.csv` vs `reference_tagged_segment.csv` for the 4 IDs.

2. **Fix 2 on the 4 doctor consultations**  
   `scripts/rejoin_simcost_alignment.py --run-dir <old_run>`  
   Diff `mc_join_table.csv` vs `mc_join_table_simcost.csv` for incorrect rows /
   `prescription↔across`-style pairs.

3. **Incorrect MC in context**  
   Open each consultation's `transcript_reference_normalised.txt` +
   `transcript_hypothesis_normalised.txt` next to `mc_join_table.csv` rows
   with `is_correct=false`. Confirm alignment (ref word ↔ hyp word + conf).

4. **Multi-word / concept-level confidence** — now in the pipeline:
   - `mc_join_table.csv` still has one row per medical **word** (+ `concept_id`)
   - `mc_concept_join_table.csv` has one row per **concept mention**
     (`blood pressure` → one row; `conf_mean` = geo-mean of member word confs;
     `conf_min` = weakest word; `is_correct` = all member words correct)
   - `analyse_q1.py --level concept` (default) AUROC on concept rows
   - Offline rebuild without re-ASR: `python scripts/rebuild_concept_join.py --run-dir <run>`

## What “flat” means (fluency gap)

**Flat** = the whole consultation transcript is one continuous string after
Wing normalisation: lowercase, punctuation removed, Doctor/Patient turns
joined with spaces. Example:

```text
# NOT flat (has turn/sentence boundaries — good for NER):
Doctor: Do you drink alcohol?
Patient: Okay, so about my medication...

# Flat (BasicTextNormalizer output — bad for NER):
do you drink alcohol okay so about my medication
                ^^^^^^^^^^^^
                NER can emit junk span "alcohol okay"
```

- **Join-table tagging** uses TextGrid intervals → **not flat** (fix 3).
- **`wer_summary.mc_wer`** still feeds UMLS the already-joined norm string →
  can still behave **flat-ish** for scoring. Prefer concept/word join metrics
  for claims until that path also gets real segments.
