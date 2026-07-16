# Segment-aware medical concept extraction (fix record)

## Problem

Wing's MC-WER pipeline runs scispaCy NER over **one flat string** after `BasicTextNormalizer` (lowercase, punctuation removed). PriMock57 transcripts are multi-turn dialogues; without sentence/turn boundaries the NER emits spans that **straddle two utterances**, e.g.:

| Flat normalised glue | Junk `med_term` | Real clinical token |
|----------------------|-----------------|---------------------|
| `...drink alcohol okay so...` | `alcohol okay` | `alcohol` (end of Q) + `okay` (start of A) |
| `...medication anymore pain...` | `medication anymore` | medication mention + "anymore" from next turn |
| `...difficulties swallowing...` | `difficulties swallowing` | patient phrase + doctor question |

`transform_units` in `calculate_metrics.calc_mc_wer` only replaces spaces with underscores inside a term it is already given — it does **not** create these junk strings.

## OG Wing repo: same limitation

Confirmed in upstream paths (unchanged behaviour until this fix):

1. **`prepare_primock57.clean_transcript_primock`** — strips `Doctor:`/`Patient:` prefixes, joins all lines with a space, then `pre_process_transcript` (including `basictextnormalizer: True`).
2. **`custom_dataset.get_medical_term_stats`** — `nlp.pipe` over the flat `label` column.
3. **`calculate_metrics.calc_dataset`** — tags predictions the same way on flat `norm_pred`.

Our Q1 pipeline (`run_q1_pipeline.tag_reference_umls`) inherited the same pattern (NER on full Wing-normalised reference string).

## Fix (this repo)

| File | Change |
|------|--------|
| `dataset_prepare/medical_ner.py` | **New.** Segment-bounded NER; punctuation kept for NER input; map entities onto per-segment Wing-normalised words. |
| `dataset_prepare/custom_dataset.py` | `get_medical_term_stats` defaults to segment-aware; `segment_aware=False` reproduces flat legacy path. |
| `dataset_prepare/prepare_primock57.py` | Stores `label_segments` (Doctor/Patient turns); flat `label` unchanged for WER. |
| `run_q1_pipeline.py` | `tag_reference_umls` uses TextGrid intervals as NER segments. |
| `calculate_metrics.py` | Passes `d_configs` into segment-aware prediction tagging. |

### NER input vs scoring text

- **NER input:** each segment through `pre_process_transcript` with `basictextnormalizer=False` and punctuation retained.
- **WER / alignment text:** unchanged — full transcript still flattened with `basictextnormalizer=True`.

## Population change: re-tag + re-join (fix 3 isolation)

Segment-aware NER changes **which reference words count as medical** — i.e. the
join-table rows, N, the word-level error rate, and the AUROC sample. To make that
delta explainable on its own, `scripts/retag_rejoin_segment_ner.py`:

1. keeps the hypothesis side frozen (reuses `word_confidence.csv` from the original run — no re-transcription);
2. re-tags references segment-aware from the TextGrids;
3. re-aligns with the same `tier1_analysis.align` and re-joins with the same join logic;
4. writes `reference_tagged_segment.csv` + `mc_join_table_segment.csv` next to the originals (never overwrites), plus a run-level `segment_retag_comparison.csv/.json` with old-vs-new N, subs/dels, and error rate per consultation and pooled.

```bash
# AWS/Linux only (scispaCy + UMLS)
python scripts/retag_rejoin_segment_ner.py \
    --run-dir results/q1/<timestamp> \
    --transcripts-dir logs/primock57_smoke_test/primock57/transcripts \
    --channel doctor

# New-population AUROC without touching the original results:
python analyse_q1.py --run_dir results/q1/<timestamp> \
    --join_glob '**/mc_join_table_segment.csv' --out_suffix _segment
```

Do **not** combine this comparison with metric changes (term-level vs word-level
MC-WER, "fix 1") in one delta: fix 1 changes the metric, fix 3 changes the data.
Report them separately.

## Test

```bash
# Linux / Docker (scispaCy required)
python scripts/test_medical_concept_segments.py

# Optional: real PriMock57 combined transcript
python scripts/test_medical_concept_segments.py --transcript /path/to/day2_consultation09.txt
```

Docker (from repo root):

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.mcwer -t asr-mcwer:latest .
docker run --rm --platform linux/amd64 -v "$PWD:/workspace" -w /workspace asr-mcwer:latest \
  python scripts/test_medical_concept_segments.py
```

Results written to `logs/mc_ner_segment_fix/test_results.json`.

## Regression flag

To compare against pre-fix flat extraction:

```python
ds.get_medical_term_stats(..., segment_aware=False)
```
