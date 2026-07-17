---
name: Clean ASR Pipeline v2 (post 4-file audit)
overview: Copy of clean_asr_pipeline_0fed01b7 adjusted after the 4-file AWS test run — drops Metric 1 from default outputs, preserves the symmetric MC-WER term lists with S/D/I ops, fixes punctuation-aware hypothesis segment NER, adds UK/US spelling normalisation, fixes align_mode both in validity analysis, adds sample-size-scaled calibration dots and consistent N reporting, and defines a 2-file AWS verification run plus a Whisper-vs-model-agnostic pipeline flow chart. v3 (post-clarification) adds professional baseline/upstream naming, a general all-word confidence AUROC baseline, persisted calibration bin tables + ECE with a quantile toggle, per-consultation MC-list JSON, a row-level graded-vs-flat attribution diff, per-channel pooled breakdown, a selectable headline arm, and a 4-hour experiment plan.
todos:
  - id: drop-metric1
    content: Drop word-level MC error rate (Metric 1) from summary/side-by-side outputs
    status: pending
  - id: mcwer-symmetric-list
    content: Persist symmetric MC-WER term lists + per-token S/D/I alignment artefact
    status: pending
  - id: hyp-segment-punct
    content: Fix hypothesis segment NER to use raw punctuated Whisper text
    status: pending
  - id: spelling-norm
    content: Add EnglishSpellingNormalizer (UK→US) toggle applied symmetrically to ref+hyp
    status: pending
  - id: align-mode-fix
    content: Fix validity analysis to cover all align modes; add align side-by-side table
    status: pending
  - id: calibration-n
    content: Calibration dots sized by bin count; report n_total/n_scored/n_excluded consistently
    status: pending
  - id: two-file-test
    content: 2-file AWS verification run (--mc_mode both --align_mode both) + checklist
    status: pending
  - id: flowchart-doc
    content: Add Whisper-specific vs model-agnostic flow chart to PIPELINE.md
    status: pending
  - id: rename-baseline
    content: Rename wing/OG → baseline/umls/upstream across active code + docs
    status: completed
  - id: general-auroc
    content: General (all-word) confidence AUROC baseline vs MC AUROC
    status: completed
  - id: calibration-bins-ece
    content: Persist calibration bin table + ECE; equalwidth/quantile toggle
    status: completed
  - id: mc-entities-json
    content: Per-consultation MC-list JSON (ref+hyp terms, counts)
    status: completed
  - id: graded-flat-diff
    content: Row-level graded-vs-flat attribution diff with ±8 context
    status: completed
  - id: per-channel
    content: Per-channel pooled breakdown (patient vs doctor robustness axis)
    status: completed
  - id: headline-arm
    content: Selectable headline arm for calibration + quadrants
    status: completed
  - id: experiment-plan
    content: 4-hour experiment plan (4-file both-forks smoke → full-dataset segment-vs-flat)
    status: pending
isProject: false
---

# Clean Whisper Case-Study Pipeline — v2 (post 4-file audit)

This is the adjusted copy of `clean_asr_pipeline_0fed01b7.plan.md`. The original design (stage map, Wing reuse, experiment tree, three-level question framing) is unchanged and reproduced below. Section "v2 updates" is new and takes precedence where it conflicts with the original text.

---

## v2 updates after the 4-file test run

### U1. Drop Metric 1 (word-level MC error rate) from default outputs
- Remove `n_mc_word`, `word_mc_error_rate` from `WER_SUMMARY_FIELDS` in [ASR_metrics.py](ASR_metrics.py) and from `write_side_by_side` in [run_case_study.py](run_case_study.py).
- The word-level **join table stays** (it feeds the concept rollup and word-level AUROC for the word-vs-concept comparison); only the error-rate metric is dropped from reports.

### U2. Preserve the symmetric MC list behind Wing MC-WER (S/D/I visibility)
`compute_wer_and_mc_wer` already computes `ref_med_terms`, `pred_med_terms` and jiwer measures on the underscore-joined concept tokens, but never writes them out.
- New per-consultation artefact `mc_wer_terms_{suffix}.csv`: one row per aligned concept token with `ref_token`, `hyp_token`, `op` (hit/sub/del/ins), taken from `jiwer.process_words(...).alignments`.
- Also append `ref_med_terms` / `pred_med_terms` columns to `wer_summary.csv` (per-consultation only, not pooled rows).
- This makes visible how the model captures each concept: substitution vs deletion vs insertion at the MC-WER level, and lets MC-WER be cross-checked against concept MC error (Metric 2).

### U3. Punctuation-aware hypothesis segment NER (bug fix)
- **Root cause:** [run_case_study.py](run_case_study.py) passes `hyp_norm` (already `BasicTextNormalizer`-stripped) into `tag_hypothesis_text`, so `split_sentences` finds no punctuation and segment mode degenerates to flat NER on the hypothesis → junk spans like `alcohol no yeah` in `hypothesis_tagged_segment.csv`.
- **Fix:** pass Whisper's raw punctuated `full_text` into `tag_hypothesis_text`; `tag_words_from_segments` already NERs the punctuated segment and maps entities onto Wing-normalised words. Add an assertion that the resulting normalised hyp word sequence equals the `word_confidence.csv` sequence.
- Reference side is already correct (TextGrid intervals keep punctuation; `ner_d_configs` disables the normalizer for NER input).
- **Flat mode intentionally keeps the junk** (`yeah` etc.) — it is the Wing-legacy behaviour and serves as the segment-vs-flat evidence for the pipeline recommendation. Document this in the run README.

### U4. UK/US spelling normalisation
- Add config toggle `english_spelling_normalisation: True` under `dataset:` in [configs.yaml](configs.yaml), implemented in `pre_process_transcript` ([dataset_prepare/custom_dataset.py](dataset_prepare/custom_dataset.py)) via `whisper_normalizer.english.EnglishSpellingNormalizer` (UK→US dictionary only — no number/contraction side effects, unlike full `EnglishTextNormalizer`).
- Applied symmetrically: ref transcript, hyp transcript, and per-word hyp normalisation in `apply_wing_norm_keep_conf` all flow through `pre_process_transcript`, so one change covers all.

### U5. align_mode: fix + actually test it
- **Bug:** the validity loop in `run_case_study.py` only analyses `align_modes[0]`, and `parse_modes("both")` returns alphabetically sorted `["flat", "graded"]` — so `--align_mode both` would analyse flat only and silently skip graded.
- **Fix:** loop validity analysis over all `(mc_mode, align_mode)` suffixes; add `stageB_align_side_by_side.csv` (Metric 2, AUROC, high-conf-incorrect count for graded vs flat, holding mc_mode=segment).
- The 2-file AWS test runs `--align_mode both` (first real exercise of this fork).

### U6. Calibration curve: dot size ∝ bin sample size
- In `reliability_curve` ([confidence_validity_analysis.py](confidence_validity_analysis.py)): replace `ax.plot(xs, ys, "o-")` with a line plus `ax.scatter(xs, ys, s=...)` where `s` scales with per-bin count; annotate each dot with its bin n.
- Label shows both populations: `N_scored` (rows with confidence) and `N_total` (all join rows).

### U7. Sample-size consistency (62 vs 64 / 76 vs 77 — explained, then made explicit)
- **Cause:** deleted concepts/words have no hypothesis word → empty confidence → `arm_labels_scores` skips them. Plot/AUROC N = scored rows; `main_summary.csv` N = all join rows. 64 − 2 fully-deleted concepts = 62; 77 − 1 deleted word = 76.
- **Fix (reporting, not scoring):** every validity output (`results_*.json`, calibration label, `arms_comparison.csv`, `stakeholder_metrics.md`) reports `n_total`, `n_scored`, `n_excluded_no_conf`; `main_summary.csv` keeps `n_mc_concept` (total) and gains `n_mc_concept_scored`. Deletions remain errors in Metric 2 but cannot enter AUROC/calibration (no confidence exists) — state this in the README.

### U8. 2-file AWS verification run (before any full run)
```bash
python run_case_study.py \
  --consultations day1_consultation01,day2_consultation09 \
  --channel patient \
  --mc_mode both --align_mode both \
  --device cuda
```
Pass checklist:
1. `hypothesis_tagged_segment.csv` — no cross-punctuation MCs (the `alcohol, no, yeah` case tags nothing or `alcohol` only); flat file may still show junk (expected, evidence).
2. `mc_wer_terms_{suffix}.csv` present with hit/sub/del/ins rows; S/D/I counts reconcile with `wing_mc_wer`.
3. `wer_summary.csv` has no Metric 1 columns; has `ref_med_terms`/`pred_med_terms`.
4. Four join stacks exist (segment/flat × graded/flat); `results_*_{mode}_flat.json` and graded both present; `stageB_align_side_by_side.csv` written.
5. Calibration PNGs show size-scaled dots; label N equals `n_scored` and `n_total` matches `main_summary.csv`.
6. Ref/hyp normalised transcripts show US spellings for known UK words (e.g. paracetamol stays, "diarrhoea"→"diarrhea").

### U10. MC-WER term lists sourced from mode-specific tagged rows (segment-vs-flat now reflected in `mc_wer` + S/D/I)
- **Bug found on the 4-file AWS run:** `compute_wer_and_mc_wer` ([ASR_metrics.py](ASR_metrics.py)) rebuilt its MC term lists with a fresh `get_medical_term_stats` pass on the already-flat, punctuation-stripped norm strings. Two problems:
  1. **Hang.** `get_medical_term_stats` defaults to `segment_aware=True`; on a flat string `split_sentences` returns one giant pseudo-segment, routing through `collect_entities_from_segments` + O(n²) `_find_word_span`. The run stalled silently right after `hypothesis_tagged_flat.csv` (before `mc_wer_terms_flat.csv`), reproducibly on every consultation.
  2. **Fork-blind metric.** Because that extraction was flat and independent of `--mc_mode`, `mc_wer` and its S/D/I decomposition were **identical** for segment vs flat — the fork never reached the headline MC-WER number.
- **Fix (Option A):** `compute_wer_and_mc_wer` now builds `ref_med_str`/`pred_med_str` from the **mode-specific tagged rows** (`ref_tagged_for_terms`/`hyp_tagged_for_terms`) via `unique_med_terms_from_tagged`. `med_term` already holds the full (possibly multiword) entity surface, so `_transform_units` underscore-joins concepts (`blood pressure` → `blood_pressure`) with no separate reconstruction. The `get_medical_term_stats` call (and the hang) is removed from this path; `nlp`/`linker`/`d_configs`/`umls_extraction` stay in the signature for caller compatibility.
- **Effect:** flat NER's cross-utterance `alcohol no yeah` vs segment NER's `alcohol` now produce different term lists → different `mc_wer`, `mc_substitutions/deletions/insertions`, visible in `pooled/mc_wer_decomposition.csv` and `pooled/mc_mode_side_by_side.csv`.
- **Trade-off (accepted):** `mc_wer` is no longer numerically identical to Wing's upstream `calc_mc_wer` flat term lists (unique-concept, mode-aware term set instead of flat repeated-mention extraction). This is the intended change so the segment-vs-flat fork is measurable at the MC-WER level, not only in Metric 2 / entity counts / AUROC.

### U9. Pipeline flow chart — Whisper case study vs model-agnostic

`word_confidence.csv` (`word, start, end, confidence...`) is the contract between the two halves: any ASR model that emits word-level confidence can replace the Whisper block.

```mermaid
flowchart TB
  subgraph prep [Model-agnostic - data preparation]
    prepD[prepare_primock57 - manifest and TextGrid refs]
    audioP[process_audio - Silero VAD]
  end
  subgraph wsp [Whisper case study only]
    inferW[run_inference_WP - whisper-timestamped, decoder anti-hallucination, logprob capture]
    confW[confidence_extraction_WP - 3 aggregation arms: conf_mean, conf_last, conf_first]
    armsW[arms comparison - which aggregation is best]
  end
  subgraph mcpipe [Model-agnostic - MC confidence assessment]
    normT[pre_process_transcript - symmetric ref and hyp + UK to US spelling]
    mcE[MC_extraction - segment or flat UMLS NER]
    joinA[MC_confidence_alignment - graded or flat join + concept rollup]
    metricsA[ASR_metrics - WER, Wing MC-WER + symmetric term list, concept MC error]
    validA[confidence_validity_analysis - AUROC, calibration, quadrants]
  end
  wcCSV[word_confidence.csv - model interface]

  prepD --> audioP --> inferW
  inferW --> confW --> wcCSV
  inferW --> normT
  wcCSV --> joinA
  normT --> mcE --> joinA
  joinA --> metricsA
  joinA --> validA
  validA --> armsW
```

- **Whisper-specific:** `run_inference_WP.py`, `confidence_extraction_WP.py` (token-logprob arms), the arms-comparison slice of validity analysis, decoder anti-hallucination settings.
- **Model-agnostic (the proposed NHS MC-confidence assessment pipeline):** dataset prep, VAD, symmetric transcript normalisation, MC extraction (segment mode recommended, flat kept as evidence), MC–confidence alignment, MC metrics, AUROC/calibration/quadrant validity analysis.

---

## v3 updates (post-clarification) — implemented

### N1. Professional naming: "baseline" / "upstream" (replaces "Wing" / "OG")
- "baseline" = functionality reused unchanged from the upstream repo
  [`nhsengland/ASR_Core20Plus5`](https://github.com/nhsengland/ASR_Core20Plus5).
- Code renames (active modules only; `archive/` left frozen):
  - `wing_mc_wer` → **`mc_wer`** (CSV column in `main_summary.csv`, `wer_summary.csv`;
    `write_side_by_side` label `mc_wer_pooled`). ⚠️ persisted column — renamed **before**
    the full run so all artefacts are consistent.
  - `apply_wing_norm` / `apply_wing_norm_keep_conf` → **`apply_baseline_norm`** /
    `apply_baseline_norm_keep_conf` (`confidence_extraction_WP.py`); local `wing_piece` →
    `norm_piece`.
  - `use_wing_extraction` → **`umls_extraction`** (`ASR_metrics.compute_wer_and_mc_wer`,
    `run_case_study.py`).
  - Docstrings/comments: "Wing MC-WER" → "baseline MC-WER", "Wing pre_process_transcript"
    → "baseline transcript normalisation", "Wing-legacy flat NER" → "baseline flat NER",
    "Wing OG" → "upstream modules (`nhsengland/ASR_Core20Plus5`)".
- Docs: `README.md` gains a "Naming: baseline and upstream" note explaining
  `apply_baseline_norm`, `mc_wer`, and baseline flat NER; `PIPELINE.md` blockquote +
  "Upstream baseline modules" section with the repo URL.

### N2. General (all-word) confidence AUROC baseline
- **Gap closed:** previously only *medical* words entered any join table, so there was no
  general-confidence AUROC to compare MC-confidence against.
- `MC_confidence_alignment.build_word_join(..., medical_only=True)` — new flag; `False`
  admits every reference word.
- `run_case_study.py` writes `word_join_general_{graded|flat}.csv` per consultation, then
  `confidence_validity_analysis` pools them into `results_word_general_{suffix}.json`
  (+ calibration + quadrants). Stakeholder markdown reports MC vs general AUROC side by side.

### N3. Persisted calibration bin table + ECE (+ quantile toggle)
- `calibration_bins(rows, arm, n_bins, strategy)` returns the per-bin table
  (`bin_lo/bin_hi/mean_confidence/empirical_accuracy/n`) and **ECE**
  = Σ (n_b/N)·|acc_b − conf_b|.
- Written to `calibration_bins_{level}_{suffix}.csv` (ECE in header comment) and `ece`
  added to `results_*.json`; the PNG reuses the same bins (label shows ECE).
- `--calibration_bins {equalwidth,quantile}` — quantile = equal-count bins (reduce
  per-bin noise at small N; uneven widths).

### N4. Per-consultation MC-list JSON
- `count_mc_entities` (was defined but unused) is now wired; `pooled/mc_entities.json`:
  `{consultation_id: {mc_mode: {channel, n_mc_words_ref/hyp, n_mc_concepts_ref/hyp,
  ref_terms:[...], hyp_terms:[...]}}}`. This is the "consultation → extracted MC list"
  artefact for qualitative sense-checking.

### N5. Row-level graded-vs-flat attribution diff
- `MC_confidence_alignment.build_align_diff(...)` runs the join graded and flat on the same
  ref/hyp and emits a row for each MC word where the aligned hypothesis word **or** its
  confidence differs, with **±8-word context** on ref and both hyp sides
  (`ref_context`, `hyp_graded_context`, `hyp_flat_context`, `conf_delta`).
- Written to `align_graded_vs_flat_diff.csv` per consultation when `--align_mode both`.
  This turns the "reference *severe* → hypothesis *very* inherits 0.3 not 0.7" point into a
  table. (Uses the last-tagged MC set, i.e. segment when `--mc_mode both`.)

### N6. Per-channel pooled breakdown (robustness axis)
- Each metric row carries a `channel` field; `pool_and_macro(..., channel_filter=...)`
  emits `pooled_{patient|doctor}` / `macro_mean_{patient|doctor}` rows in `main_summary.csv`
  when `--channel both`. With one dataset, patient-vs-doctor is the one internal-replication
  axis available.

### N7. Selectable headline arm
- `--headline_arm {conf_mean,conf_last,conf_first,conf_min}` drives the calibration curve +
  quadrants (previously hardcoded `conf_mean`); all arms are still reported in
  `arms_comparison.csv`.

### N8. New / changed output artefacts (v3)
```text
results/case_study_whisper/<run_id>/
  <consultation>/
    word_join_general_{graded|flat}.csv     # N2
    align_graded_vs_flat_diff.csv           # N5 (when --align_mode both)
  pooled/
    main_summary.csv                        # + channel col; + pooled_{ch}/macro_mean_{ch} (N6); mc_wer col (N1)
    mc_entities.json                        # N4
    calibration_bins_{level}_{suffix}.csv   # N3 (+ ece header)
    results_{level}_{suffix}.json           # + ece, headline_arm, calibration_strategy
    results_word_general_{graded|flat}.json # N2
    stakeholder_metrics.md                  # + ECE + general baseline block
```

---

## Experiment plan (≈4 hours, on AWS GPU)

**Framing:** one dataset (PriMock57), acted consultations, two channels, one ASR model →
present as a **feasibility + methodology demonstration and a reference implementation of the
assessment pipeline**, not a Whisper benchmark or clinical validation. Use patient-vs-doctor
as the sole robustness axis (N6). State limits plainly.

**GPU note:** whisper-timestamped large-v3 dominates runtime (~RTF 0.3–0.5). All 114
channel-files ≈ 5–7 h on a T4 → will not fit 4 h. Use `g5.xlarge` (A10) and/or run the timed
full pass on **one channel (57 files)**; keep the other channel as a follow-up.

### Phase 1 — 4-file smoke, both forks, 3 arms (~25–35 min)
```bash
python run_case_study.py \
  --consultations day1_consultation01,day4_consultation06,day2_consultation09,day5_consultation02 \
  --channel patient --mc_mode both --align_mode both \
  --device cuda
```
This is the **only** run that exercises graded-vs-flat (the full run drops to graded).
Qualitative checks:
- `hypothesis_tagged_segment.csv` vs `hypothesis_tagged_flat.csv` — segment has no
  cross-punctuation junk; flat intentionally does.
- `align_graded_vs_flat_diff.csv` (N5) — pick the clearest concept for the "severe/very" slide.
- `mc_entities.json` (N4) — do extracted ref MCs make clinical sense?
- U8 checklist (v2) still passes.

### Phase 2 — whole dataset, segment-vs-flat fork, 3 arms (~2.5–3.5 h)
```bash
python run_case_study.py \
  --channel patient --all --mc_mode both --align_mode graded \
  --device cuda
# stretch / follow-up: --channel both (adds per-channel pooled rows, N6)
```

### Results: qualitative vs presentation
| Output | Artefact | Use |
|--------|----------|-----|
| AUROC table (concept, per arm, segment vs flat, ±CI) + ECE | `arms_comparison.csv`, `results_concept_*.json` | present (headline) |
| MC vs **general** confidence AUROC | `results_concept_*` vs `results_word_general_*` | present (N2) |
| Calibration curves + bin tables | `calibration_curve_*.png`, `calibration_bins_*.csv` | present |
| WER vs baseline MC-WER vs concept error (pooled+macro, per channel) | `main_summary.csv` | present |
| MC totals / correct / S·D·I, segment vs flat | `main_summary.csv`, `mc_wer_decomposition.csv`, `mc_mode_side_by_side.csv` | present |
| Quadrant counts + high-conf-incorrect examples | `quadrants_concept_*.md` | present + curated qualitative |
| graded-vs-flat attribution demo | `align_graded_vs_flat_diff.csv` | qualitative (1 worked example) |
| Extracted MC list sanity | `mc_entities.json`, `*_tagged_*` | qualitative (appendix) |

### Placeholders to mark now (fill after the full run)
Headline concept AUROC+CI+ECE; high-conf-incorrect count/rate + 2–3 example concepts;
WER vs MC-WER vs Metric 2 gap at full N; segment-vs-flat deltas; graded-vs-flat worked
example; MC-vs-general AUROC gap; per-channel AUROC/calibration; arms-comparison winner;
n_total/n_scored/n_excluded at scale.

---

# Original plan (v1 content, retained)

## Assessment of your plan

Your stage list is mostly right. Two corrections and one clarification:

1. **Why `rebuild_concept_join.py` / `rejoin_simcost_alignment.py` feel 零碎** — yes: they are retrofit scripts that re-process frozen CSVs so Fix 2/3 deltas could be measured without re-transcription. In the clean pipeline their logic moves **inline** (graded align + concept rollup in one join stage). Those scripts stay as optional isolation tools, not pipeline stages.

2. **Whisper normalizer vs UK/US + plurals** — Wing’s `BasicTextNormalizer` only lowercases/strips punctuation. `EnglishTextNormalizer` already does UK→US spelling. Neither folds plurals. **v2:** implemented as `EnglishSpellingNormalizer` toggle (U4); plural-folding stays optional/off.

3. **`confidence_extraction_WP.py` vs `pre_process_transcript`** — confidence aggregation is on **token logprobs from inference**, not on normalized text. Link them only by: normalize hyp words the same way as ref before alignment. Do not put logprob arms inside transcript preprocessing.

---

## Design principles

- **Reuse Wing OG names** when the OG module can be used: [`prepare_primock57.py`](dataset_prepare/prepare_primock57.py), [`process_audio.py`](process_audio.py), [`run_inference.py`](run_inference.py), [`pre_process_transcript`](dataset_prepare/custom_dataset.py), [`calculate_metrics.py`](calculate_metrics.py) / `calc_mc_wer`.
- **New files only when Wing cannot cover the job** (word confidence, MC–confidence join, confidence validity).
- **No internal test names** (`stage5_`, `tier1_`, `smoke`, `q1`) in public stage names.
- **Fixes live in the main path**, not as post-hoc CSV rewrites:
  - Fix 1: symmetric MC extraction on ref + hyp
  - Fix 2: similarity-graded alignment (`align(..., graded=True)`)
  - Fix 3: segment-aware scispaCy NER ([`medical_ner.py`](dataset_prepare/medical_ner.py)) — **v2: now also genuinely segment-aware on the hypothesis side (U3)**

```mermaid
flowchart LR
  prep[prepare_primock57]
  audio[process_audio]
  infer[run_inference_WP]
  norm[pre_process_transcript]
  conf[confidence_extraction_WP]
  mc[MC_extraction]
  join[MC_confidence_alignment]
  metrics[ASR_metrics]
  valid[confidence_validity_analysis]
  prep --> audio --> infer --> norm
  infer --> conf
  norm --> mc --> join
  conf --> join
  join --> metrics
  join --> valid
```

---

## Stage map (files, components, I/O)

### 0. Orchestrator — `run_case_study.py` — **dataset-scalable by design**
CLI shape (unchanged from v1):
- `--dataset primock57`, `--consultations id1,id2,...` or `--all`, `--manifest`, `--primock_root`, `--channel {patient,doctor,both}`, `--out_dir`, `--vad`/`--no_vad`, thresholds
- **`--mc_mode {segment,flat,both}`** — user-selectable; audits use `both`
- **`--align_mode {graded,flat,both}`** — **v2: validity analysis now covers every selected align mode (U5)**

### 1. Dataset prep — Wing OG [`dataset_prepare/prepare_primock57.py`](dataset_prepare/prepare_primock57.py)
Per-channel manifest (`patient`/`doctor`/`both`/`mixed`), unchanged.

### 2. Audio preprocessing — Wing OG [`process_audio.py`](process_audio.py)
Silero VAD via `AudioProcessor`, lazy SpeechBrain import, unchanged.

### 3. Inference — `run_inference_WP.py` (Whisper-specific)
whisper-timestamped `large-v3` + anti-hallucination decoder settings + `install_logprob_capture`. Unchanged.

### 4. Transcript preprocessing — Wing OG `pre_process_transcript`
- Applied symmetrically to ref and hyp.
- **v2 (U4):** `english_spelling_normalisation` toggle (UK→US via `EnglishSpellingNormalizer`), default on for the case study. Plural folding stays off.
- Audit artefact: side-by-side normalised transcripts.

### 5. Confidence extraction — `confidence_extraction_WP.py` (Whisper-only)
`conf_mean` / `conf_last` / `conf_first` from token logprobs → `word_confidence.csv`. This CSV is the **model-agnostic interface** (U9).

### 6. MC extraction — `MC_extraction.py`
- scispaCy `en_core_sci_lg` + UMLS linker (score ≥ 0.70, disease/med/procedure TUIs), `--mc_mode segment|flat|both`, symmetric ref+hyp.
- **v2 (U3):** hypothesis segment mode consumes **raw punctuated Whisper text**, sentence-splits it, then maps onto normalised words — no more `alcohol no yeah` merged spans. Flat mode intentionally reproduces Wing-legacy junk as comparison evidence.
- Out: `reference_tagged_{mode}.csv`, `hypothesis_tagged_{mode}.csv`.

### 7. MC–confidence alignment — `MC_confidence_alignment.py`
- Graded (Fix 2) or flat join; word join table + concept rollup (geo-mean, `conf_min`) + `substitution_audit_{mode}.csv`. Unchanged mechanics.

### 8. ASR metrics — `ASR_metrics.py` (+ Wing `calc_mc_wer`)
**v2 metric set (U1, U2):**

| Name | Unit | Status |
|------|------|--------|
| **WER** (pooled + macro, S/D/I) | word | primary |
| **Wing MC-WER** via `calc_mc_wer` | concept token | primary, Wing-comparable; **now ships its symmetric term lists + per-token hit/sub/del/ins in `mc_wer_terms_{suffix}.csv`** |
| **Concept-level MC error rate (Metric 2)** `(S+D)/N_mc` | concept | primary join-table view |
| ~~Word-level MC error rate (Metric 1)~~ | word | **dropped from outputs (U1)** — join table retained for rollup + word-level AUROC only |

- Emit per (mc_mode × align_mode); side-by-side tables when a fork is `both` (`mc_mode_side_by_side.csv`, **new** `stageB_align_side_by_side.csv`).
- **v2 (U7):** `main_summary.csv` gains `n_mc_concept_scored` beside `n_mc_concept`.

### 9. Confidence validity — `confidence_validity_analysis.py`
- AUROC (+ bootstrap CI) word/concept, all arms, **per (mc_mode × align_mode) (U5)**.
- Calibration curve — **v2 (U6):** dot size ∝ bin count, bin-n annotations, `N_scored`/`N_total` in label.
- 2×2 quadrants at high/low thresholds, with in-text context.
- **v2 (U7):** all outputs carry `n_total` / `n_scored` / `n_excluded_no_conf`.

---

## Experiment tree (unchanged, with U5 note)

Same forks as v1: `--mc_mode` (segment/flat), `--align_mode` (graded/flat), plus within-run axes (arms, word-vs-concept, S/D/I). `--align_mode both` is now actually analysed end-to-end (U5). Stage A changes the MC population (N differs); Stage B does not.

| Stage | Change | Hold fixed | Look at |
|-------|--------|------------|---------|
| **0 Main** | — | segment + graded | WER, Wing MC-WER, Metric 2, AUROC(mean), S/D/I, quadrants |
| **A MC** | segment vs flat | align=graded | entity count, Wing MC-WER, Metric 2, MC AUROC |
| **B Align** | graded vs flat | mc=segment | Metric 2, AUROC, # high-conf-incorrect |
| **C Within** | arms / word vs concept | main | AUROC table; calibration; quadrants |

**2-file AWS test = both forks on: `--mc_mode both --align_mode both` (4 stacks) — see U8.**

---

## Levels framing (unchanged from v1)

- **Level 1 (NHS stakeholder):** AUROC, calibration, high-conf-incorrect quadrants, Wing MC-WER + Metric 2 beside WER + S/D/I.
- **Level 2 (pipeline trustworthiness, model-agnostic):** qualitative audit of tagged MCs (`*_tagged_{mode}.csv`), join tables, substitution contexts; segment-vs-flat and graded-vs-flat side-by-sides as supporting numbers. U3 punctuation evidence lives here.
- **Level 3 (Whisper appendix):** arms comparison, word-vs-concept confidence, normalised transcript sanity.

---

## Run layout (v2 additions marked)

```text
results/case_study_whisper/<run_id>/
  day1_consultation01/
    transcript_reference_normalised.txt
    transcript_hypothesis_normalised.txt
    word_confidence.csv
    reference_tagged_{segment|flat}.csv
    hypothesis_tagged_{segment|flat}.csv
    mc_join_table_{suffix}.csv
    mc_concept_join_table_{suffix}.csv
    substitution_audit_{suffix}.csv
    mc_wer_terms_{suffix}.csv          # NEW (U2): symmetric list + hit/sub/del/ins
    wer_summary.csv                    # no Metric 1; + ref/pred_med_terms (U1, U2)
  pooled/
    main_summary.csv                   # + n_mc_concept_scored (U7)
    mc_mode_side_by_side.csv
    stageB_align_side_by_side.csv      # NEW (U5)
    mc_wer_decomposition.csv
    arms_comparison.csv                # + n_total/n_scored (U7)
    results_{level}_{suffix}.json      # all align modes (U5); + n fields (U7)
    calibration_curve_{level}_{suffix}.png  # sized dots (U6)
    quadrants_{level}_{suffix}.md
    stakeholder_metrics.md
```

---

## Implementation order (v2)

1. U1 drop Metric 1 from outputs; U2 `mc_wer_terms_{suffix}.csv` + term-list columns.
2. U3 hypothesis raw-text segment NER + sequence assertion.
3. U4 `EnglishSpellingNormalizer` toggle in `pre_process_transcript` + configs.yaml.
4. U5 validity loop over all align modes + `stageB_align_side_by_side.csv`.
5. U6/U7 calibration dot sizing + consistent `n_total`/`n_scored` reporting everywhere.
6. U8 run the 2-file AWS verification (`--mc_mode both --align_mode both`), walk the checklist.
7. U9 flow chart into `PIPELINE.md`.
8. Then scale: 4-file audit re-run → full PriMock57 main path.
