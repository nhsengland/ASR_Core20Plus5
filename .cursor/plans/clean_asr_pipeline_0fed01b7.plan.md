---
name: Clean ASR Pipeline
overview: Restructure the fragmented Q1/analysis scripts into a clean, dataset-scalable Whisper pipeline that reuses Wing OG modules where possible, folds Fixes 1–3 into the main path, reports concept-level (primary) and optional word-level MC error rates, and lets users select MC extraction mode (segment / flat / both) with side-by-side comparison tables — no named delta metrics.
todos:
  - id: extract-helpers
    content: Extract graded align, conf_arms, logprob capture, concept rollup from tier1/run_q1 into named modules
    status: pending
  - id: orchestrator
    content: Add run_case_study.py with --consultations / --dataset and --mc_mode {segment,flat,both} (4-file audit uses both)
    status: completed
  - id: vad-wing-align
    content: VAD via Wing process_audio.AudioProcessor; remove silero_vad.py name clash; lazy SpeechBrain import
    status: completed
  - id: primock-channel-manifest
    content: prepare_primock57 per-channel manifest (patient/doctor/both); run_case_study --manifest + --channel
    status: completed
  - id: mc-join-inline
    content: Implement MC_extraction.py + MC_confidence_alignment.py with Fixes 1–3 inline; honour --mc_mode
    status: pending
  - id: metrics-validity
    content: ASR_metrics with WER, Wing MC-WER, concept MC error (S+D)/N_mc, optional word-level; confidence_validity_analysis.py; side-by-side segment/flat tables when both selected
    status: pending
  - id: case-study-run
    content: Run 4-consultation audit with --mc_mode both; emit audits + AUROC/arms/side-by-side MC-mode/quadrant artefacts
    status: pending
isProject: false
---

# Clean Whisper Case-Study Pipeline

## Assessment of your plan

Your stage list is mostly right. Two corrections and one clarification:

1. **Why `rebuild_concept_join.py` / `rejoin_simcost_alignment.py` feel 零碎** — yes: they are retrofit scripts that re-process frozen CSVs so Fix 2/3 deltas could be measured without re-transcription. In the clean pipeline their logic moves **inline** (graded align + concept rollup in one join stage). Those scripts stay as optional isolation tools, not pipeline stages.

2. **Whisper normalizer vs UK/US + plurals** — Wing’s `BasicTextNormalizer` only lowercases/strips punctuation. `EnglishTextNormalizer` already does UK→US spelling. Neither folds plurals. Recommendation: use `EnglishTextNormalizer` for spelling; keep plural-folding as an **optional flag** (default off — plural mismatches remain WER errors).

3. **`confidence_extraction_WP.py` vs `pre_process_transcript`** — confidence aggregation is on **token logprobs from inference**, not on normalized text. Link them only by: normalize hyp words the same way as ref before alignment. Do not put logprob arms inside transcript preprocessing.

**Recommended defaults** (ask interrupted earlier):
- New stage scripts at **repo root** (or thin wrappers), importing Wing OG modules unchanged; Wing names kept where reused.
- Spelling via `EnglishTextNormalizer`; plural fold optional/off by default.

---

## Design principles

- **Reuse Wing OG names** when the OG module can be used: [`prepare_primock57.py`](dataset_prepare/prepare_primock57.py), [`process_audio.py`](process_audio.py), [`run_inference.py`](run_inference.py), [`pre_process_transcript`](dataset_prepare/custom_dataset.py), [`calculate_metrics.py`](calculate_metrics.py) / `calc_mc_wer`.
- **New files only when Wing cannot cover the job** (word confidence, MC–confidence join, confidence validity).
- **No internal test names** (`stage5_`, `tier1_`, `smoke`, `q1`) in public stage names.
- **Fixes live in the main path**, not as post-hoc CSV rewrites:
  - Fix 1: symmetric MC extraction on ref + hyp
  - Fix 2: similarity-graded alignment (`align(..., graded=True)`)
  - Fix 3: segment-aware scispaCy NER ([`medical_ner.py`](dataset_prepare/medical_ner.py))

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

### 0. Orchestrator — `run_case_study.py` (new) — **dataset-scalable by design**
Not a “4-file only” script. The 4 consultations are just the first audit slice.

CLI shape:
- `--dataset primock57` (later: other Wing datasets from `configs.yaml`)
- `--consultations id1,id2,...` **or** `--all` (whole dataset manifest)
- **`--manifest path/to/processed/primock57.csv`** — Wing full-dataset path (VAD off by default; already in `process_audio`)
- **`--primock_root`** — ad-hoc nested clone (VAD on by default via `AudioProcessor`)
- **`--channel {patient,doctor,both}`** — filter jobs / manifest rows; `both` = 114 jobs when manifest has both channels
- `--out_dir`, `--vad` / `--no_vad`, confidence thresholds
- **`--mc_mode {segment,flat,both}`** — user-selectable. Default can be `segment` for production; **4-file audit uses `both`**. When `both`, write side-by-side tables (no named “delta” metrics).
- **`--align_mode {graded,flat,both}`** — user-selectable for the confidence-join aligner (Fix 2). Default **`graded`**. Not used by Wing WER/MC-WER. Optional A/B via `both` (side-by-side join metrics / AUROC only).

Stages 1–9 loop over whatever rows the filter selects. Job output dirs use `{consultation_id}_{channel}` when running both channels.

Replaces `run_q1_pipeline.py` as the public entrypoint (keep old file as deprecated alias if needed).

### 1. Dataset prep — Wing OG [`dataset_prepare/prepare_primock57.py`](dataset_prepare/prepare_primock57.py)
- **Keep OG name.** Clones PriMock57, builds manifest, `label_segments` for segment NER.
- **`--channel {patient,doctor,both,mixed}`** (default **`both`** for case-study pipeline):
  - `patient` / `doctor` / `both` — per-channel WAVs under `audio/{id}_{channel}.wav` + matching TextGrid (114 rows when `both`; **no SoX**).
  - `mixed` — Wing legacy SoX doctor+patient mix → `output/{id}.wav` (57 rows; for `run.sh` compat).
- **In:** PriMock57 repo + [`primock_esl.yaml`](primock_esl.yaml)
- **Out:** `datasets/primock57.csv` with `consultation_id`, `channel`, `audio`, `textgrid`, `label`, `label_segments`
- Orchestrator filters via `--consultations` / `--all` and `--channel patient|doctor|both`.

### 2. Audio preprocessing — Wing OG [`process_audio.py`](process_audio.py)
- **Keep OG name.** Silero VAD filter + optional denoise/norm from [`configs.yaml`](configs.yaml).
- **Implemented:** lazy SpeechBrain import (MetricGAN+ only when denoise enabled); public `AudioProcessor.vad_filter_waveform()`.
- Case study uses **same** `AudioProcessor` for in-memory VAD on `--primock_root` path (no standalone `silero_vad.py`).
- Anti-hallucination is **decoder-side** (stage 3), not here.
- **In:** manifest CSV
- **Out:** `processed_audio/{config}/{dataset}.csv` + filtered WAVs

### 3. Inference — `run_inference_WP.py` (new thin wrapper around Wing + confidence capture)
- Wing’s [`run_inference.py`](run_inference.py) does HF Whisper **without** per-token logprobs.
- New wrapper (Whisper-specific): `whisper-timestamped` `large-v3` + anti-hallucination decoder settings (from current `DECODER_SETTINGS` in `run_q1_pipeline.py`) + monkey-patch `install_logprob_capture` (move from [`tier1_analysis.py`](tier1_analysis.py) into this module or a small shared `whisper_logprob.py`).
- **In:** processed WAV + consultation id
- **Out per consultation:**
  - `hypothesis_raw.txt` / raw JSON
  - word list with `token_logprobs` attached (pre-aggregation)

### 4. Transcript preprocessing — Wing OG `pre_process_transcript` in [`custom_dataset.py`](dataset_prepare/custom_dataset.py)
- **Keep OG function name.** Apply **symmetrically to ref and hyp**.
- Adjust config: prefer Whisper `EnglishTextNormalizer` for UK→US; optional `--fold_plurals` flag.
- **In:** raw ref (TextGrid / label) + raw hyp
- **Out:** `transcript_reference_normalised.txt`, `transcript_hypothesis_normalised.txt`, plus tokenized word lists used downstream
- **Audit artefact:** side-by-side ref/hyp normalised transcripts (your audit #1).

### 5. Confidence extraction — `confidence_extraction_WP.py` (new, Whisper-only)
- Three arms from captured token logprobs (logic from `tier1_analysis.conf_arms`):
  - `conf_mean` = exp(mean(logprobs)) — matches library default
  - `conf_last` = exp(last)
  - `conf_first` = exp(first)
- **In:** hyp words + `token_logprobs`
- **Out:** `word_confidence.csv` (`word, start, end, conf_mean, conf_last, conf_first, n_subtokens`)
- Not model-agnostic; future wav2vec would get `confidence_extraction_<model>.py`.

### 6. MC extraction — `MC_extraction.py` (new façade over Wing + segment NER)
- Core stack stays Wing’s: **scispaCy `en_core_sci_lg` + UMLS linker** (score ≥ 0.70; TUI filters for disease/med/procedure) via `get_medical_term_stats` / [`medical_ner.py`](dataset_prepare/medical_ner.py).
- Honour **`--mc_mode`**: `segment` | `flat` | `both`. Flat = Wing legacy flat-string NER; segment = Fix 3 (per TextGrid / turn).
- Run on **both** ref and hyp (symmetric; Fix 1).
- Document linker limitations (false positives, boundary junk in flat mode).
- **In:** normalised text (+ segments / TextGrid intervals for segment mode)
- **Out per selected mode:** `reference_tagged_{mode}.csv`, `hypothesis_tagged_{mode}.csv` with `word, med_term, CUI, semantic_type (TUI→category), is_medical`
- **Audit artefact:** MC list + UMLS category (your audit #2).

### 7. MC–confidence alignment — `MC_confidence_alignment.py` (new; absorbs rebuild + rejoin)
- Graded aligner (Fix 2) from `tier1_analysis.align(graded=True)` — move here; delete dependency on retrofit scripts for the main path.
- Builds **for each selected MC mode**:
  - **Word-level** `mc_join_table_{mode}.csv`: ref MC words × aligned hyp word × conf arms × `is_correct` × `alignment_type` (match/sub/del)
  - **Concept-level** `mc_concept_join_table_{mode}.csv`: group contiguous same `med_term`+CUI; concept conf = geo-mean of member word confs; also `conf_min`; `is_correct` = all members correct (e.g. `blood pressure` = 1 concept)
- **In:** tagged CSVs + `word_confidence.csv`
- **Out:** join tables + `substitution_audit_{mode}.csv` (ref, hyp, conf, ±N-word context) — your audit #3
- Retire from main path: `rebuild_concept_join.py`, `rejoin_simcost_alignment.py` (keep under `scripts/` as offline A/B only).

### 8. ASR metrics — extend Wing [`calculate_metrics.py`](calculate_metrics.py) / thin `ASR_metrics.py` wrapper
- Prefer **calling** Wing `calc_mc_wer` + jiwer WER; wrapper adds the join-table error rates below.
- Report **three MC-related metrics** (names locked for clarity):

| Name | Unit | Example `blood pressure` | Formula / note |
|------|------|--------------------------|----------------|
| **Wing MC-WER** | concept-token edit distance via `calc_mc_wer` | 1 concept token | Symmetric term lists → jiwer WER (S+D+I)/N; primary Wing-comparable number |
| **Concept-level MC error rate** (Metric 2 — **primary join-table view**) | 1 row per concept | counts as **1** in `N_mc` | `(S+D)/N_mc` from `mc_concept_join_table` (concept wrong if any member word wrong; insertions not in ref-keyed table) |
| **Word-level MC error rate** (Metric 1 — **optional / secondary**) | 1 row per MC word | counts as **2** in `N_mc_word` | `(S+D)/N_mc_word` from `mc_join_table` |

- **Is Metric 1 necessary?** Useful but secondary: it shows whether multi-word concepts are partially recognised (`blood` correct / `pressure` wrong). For NHS-style “did we get the concept?” reporting, **Metric 2 is enough**. Keep Metric 1 as an optional column (default on for the 4-file audit, can drop later if noisy).
- Also: pool + macro **WER**; S/D/I counts and proportions for WER and Wing MC-WER.
- Emit metrics **per selected MC mode**. When `--mc_mode both`, write a **side-by-side comparison table** (segment columns next to flat columns) — no named “delta” fields.
- **In:** normalised ref/hyp + MC term lists / join tables
- **Out:** `wer_summary.csv`, `mc_error_rates.csv`, `mc_wer_decomposition.csv`, and if both modes: `mc_mode_side_by_side.csv`

### 9. Confidence validity — `confidence_validity_analysis.py` (new; replaces/extends `analyse_q1.py`)
Model-agnostic given any join table with `confidence` + `is_correct`:
- (a) AUROC (+ bootstrap CI) for word-level and concept-level, all arms — **per selected MC mode**
- (b) Calibration / reliability curve: confidence bins vs % MC correct
- (c) 2×2 quadrants at configurable high/low thresholds: high_conf_correct, high_conf_incorrect, low_conf_correct, low_conf_incorrect — counts + **in-text context** examples
- **Out:** `results.json`, `calibration_curve.png`, `quadrants.md` (qualitative high-conf incorrect list); if both modes, AUROC columns side by side in one table

---

## Experiment tree (what you can vary → what you compare)

```mermaid
flowchart TD
  root[Same audio and Whisper hyp and word_confidence]
  root --> mcFork["--mc_mode"]
  root --> alignFork["--align_mode"]
  root --> within[Within one run - not a fork]

  mcFork --> mcSeg[segment NER]
  mcFork --> mcFlat[flat NER]
  mcSeg --> mcOut["Affects: tagged MCs, entity count, Wing MC-WER, Metric1/2, MC AUROC, quadrants"]
  mcFlat --> mcOut

  alignFork --> alGrad[graded join align]
  alignFork --> alFlat[flat unit-cost join align]
  alGrad --> alOut["Affects: join tables, Metric1/2, AUROC, quadrants"]
  alFlat --> alOut
  alNote["Does NOT affect: plain WER, Wing MC-WER"]
  alOut -.-> alNote

  within --> arms["arms: conf_mean / last / first / conf_min"]
  within --> level["level: word vs concept"]
  within --> sdi["S / D / I mix"]
  arms --> withinOut["Compare: AUROC, calibration"]
  level --> withinOut2["Compare: AUROC + Metric1 vs Metric2"]
  sdi --> withinOut3["Compare: error decomposition"]
```

**Read as:** shared upstream (audio → VAD → Whisper → confidence CSV) is fixed once. Then two optional forks multiply join/MC stacks; arms/level/SDI are columns inside each stack.

| Fork / axis | Options | Side-by-side downstream metrics |
|-------------|---------|----------------------------------|
| `--mc_mode` | segment, flat (, both) | entity count, Wing MC-WER, concept MC error (Metric 2), optional word MC error (Metric 1), MC AUROC, quadrants |
| `--align_mode` | graded, flat (, both) | Metric 1/2, AUROC, quadrants only — **not** WER / Wing MC-WER |
| arms | mean, last, first (, min) | AUROC, calibration curve |
| level | word vs concept | AUROC; Metric 1 vs Metric 2 |
| (always) | — | pooled/macro WER; S/D/I |

4-file audit suggested: `--mc_mode both` + `--align_mode graded` (2 stacks). Full A/B: both×both = 4 join stacks.

**What is graded align?** Not Wing OG. Wing has no confidence join; Wing WER/MC-WER use jiwer. Graded align is Fix 2 for join only (`flat` = unit-cost Levenshtein; `graded` = similarity-weighted sub costs). Does not change WER / Wing MC-WER.

---

## Comparison strategy (avoid combination explosion)

**Do not** run full factorial as the default story. Use a **main path** + **one-axis-at-a-time** stages.

### Main path (primary report)
```text
mc_mode=segment  +  align_mode=graded  +  arm=conf_mean  +  level=concept (Metric 2)
```

### Staged A/Bs

```mermaid
flowchart TD
  main["Main: segment + graded + conf_mean + concept"]
  main --> A["Stage A: MC mode"]
  main --> B["Stage B: Align mode"]
  main --> C["Stage C: Within main"]
  A --> Aout["Hold graded. Side-by-side segment vs flat: entity count, Wing MC-WER, Metric2, MC AUROC"]
  B --> Bout["Hold segment. Side-by-side graded vs flat: Metric2, AUROC, high-conf-incorrect count"]
  C --> Cout["Arms AUROC; word vs concept; S/D/I; quadrants"]
```

| Stage | Change | Hold fixed | Look at | When |
|-------|--------|------------|---------|------|
| **0 Main** | — | segment + graded | WER, Wing MC-WER, Metric 2, AUROC(mean), S/D/I, quadrants | Always |
| **A MC** | segment vs flat | align=graded | entity count, Wing MC-WER, Metric 2, MC AUROC | 4-file: `--mc_mode both` |
| **B Align** | graded vs flat | mc=segment | Metric 2, AUROC, # high-conf-incorrect | Optional; `--align_mode both` or offline |
| **C Within** | arms / word vs concept | main (or each Stage A row) | AUROC table; Metric 1 vs 2; calibration; quadrants | Always (cheap) |

### Rules
1. **One fork at a time** when claiming causality (“segment fixes junk NER” vs “graded fixes AUROC”).
2. **Upstream once** — re-run only MC tag → join → metrics for forks.
3. **Cap stacks:** 4-file audit = 2 stacks (`mc both` × `align graded`). Full PriMock57 = **main path only**.
4. **Headline metrics:** WER + Wing MC-WER + Metric 2 + AUROC(`conf_mean`, concept). Arms / Metric 1 / flat-align = sensitivity appendix.
5. **Outputs:** `pooled/main_summary.csv` + optional `stageA_mc_mode_side_by_side.csv` / `stageB_align_side_by_side.csv` — not one mega-grid.
6. Stage A changes the MC population (N differs); Stage B does not — say so when comparing.

---

## What stays vs what goes

| Keep / reuse (Wing OG name) | New clean name | Retire from main path (keep as offline tools) |
|----------------------------|----------------|-----------------------------------------------|
| `prepare_primock57.py` | — | `run_q1_pipeline.py` → alias to `run_case_study.py` |
| `process_audio.py` | — | `rebuild_concept_join.py`, `rejoin_simcost_alignment.py` |
| `pre_process_transcript` | — | `tier1_analysis.py` (logic moved into stages 3/5/7/9) |
| `calculate_metrics.calc_mc_wer` | `ASR_metrics.py` thin wrapper | `stage5_*`, smoke-named public stages |
| `medical_ner.py` + UMLS | `MC_extraction.py` façade | — |
| — | `run_inference_WP.py`, `confidence_extraction_WP.py`, `MC_confidence_alignment.py`, `confidence_validity_analysis.py` | — |

---

## Questions this pipeline can answer (NHS-framed)

**Core stakeholder question:** Should NHS treat **medical-concept (MC) confidence reliability** as part of AVT vendor assessment?

We structure answers in three levels: what we propose NHS to use, what makes that measurement pipeline trustworthy (model-agnostic), and what is Whisper case-study-only.

### Level 1 — Stakeholder / proposed NHS evaluation outputs (main)

These are the numbers we want decision-makers to see; Whisper is the **worked case study** that shows what they look like in practice.

| # | Question | Evidence |
|---|----------|----------|
| 1 | Does MC confidence discriminate correct vs incorrect concepts? | **AUROC** (concept-level, main path) |
| 2 | Is MC confidence calibrated (high conf ≈ high % correct)? | **Calibration / reliability curve** |
| 3 | Where would over-trust hurt? | **High-conf incorrect** counts + in-context examples (quadrants) |
| 4 | How bad is ASR on clinical content vs overall? | **Wing MC-WER** + **concept MC error (Metric 2)** beside pooled/macro **WER** + **S/D/I** |

**Headline path for Level 1:** `segment` + `graded` + `conf_mean` + concept-level.

### Level 2 — Pipeline trustworthiness (model-agnostic; mainly qualitative audit)

These justify **how** to build a future MC-confidence assessment pipeline for any AVT model with word/span confidence. **Primary evidence is qualitative review**, not vendor scores. Numeric side-by-sides (entity count, AUROC) support the audit; they do not replace it.

| # | Question | Pipeline stage | How we audit | Why it matters beyond Whisper |
|---|----------|----------------|--------------|-------------------------------|
| 5 | Do derived MCs make sense (right spans, UMLS category, no junk)? | **Stage 6** `MC_extraction.py` | **Qualitative:** `reference_tagged_{mode}.csv`, `hypothesis_tagged_{mode}.csv` — spot-check MC list, CUI, semantic type; compare **segment vs flat** (`--mc_mode both`) for junk at turn boundaries | Bad MC population → wrong denominator for “confidence on MCs” on any model |
| 6 | Is ref↔hyp pairing for attaching confidence correct? | **Stage 7** `MC_confidence_alignment.py` | **Qualitative:** `mc_join_table_{mode}.csv` — check match/sub/del rows; compare **graded vs flat** (`--align_mode both`) on known bad cases (e.g. hallucination trails) | Wrong pairing → fake high-conf errors → AUROC understates reliability on any model |
| 7 | Do substitution errors look clinically meaningful in context? | **Stage 7** (primary) + **Stage 9** (stakeholder slice) | **Stage 7:** `substitution_audit_{mode}.csv` — ref/hyp ±N-word context for every sub. **Stage 9:** `quadrants.md` — high-conf incorrect examples for NHS narrative | Separates “alignment/NER artefact” from “real clinical miss” before trusting Level 1 AUROC |

**Level 2 workflow:** run Stage A/B forks → **read tagged MCs and join rows first** → use side-by-side counts/AUROC only to quantify what the qualitative pass already showed.

### Level 3 — Whisper case-study specifics (sensitivity / appendix)

Whisper-only knobs; not proposed as universal NHS policy.

| # | Question | Pipeline stage | Note |
|---|----------|----------------|------|
| 8 | Best logprob arm: **mean / last / first** (+ concept **min**)? | **Stage 5** `confidence_extraction_WP.py` → compared in **Stage 9** | Token logprobs are Whisper-specific |
| 9 | Word-level vs concept-level confidence / error (Metric 1 vs 2)? | **Stage 7** join + **Stage 8** metrics | `blood pressure` = 2 words vs 1 concept; Metric 2 remains NHS-facing unit |
| 10 | Are ref/hyp transcripts sane after normalisation? | **Stage 4** `pre_process_transcript` | `transcript_*_normalised.txt` — prerequisite for all downstream audits |

### Qualitative check map (which stage, which artefact)

```text
Stage 4  pre_process_transcript     → transcript ref/hyp side-by-side (audit #1)
Stage 6  MC_extraction              → MC list + UMLS category (audit #2)     ← Level 2 main
Stage 7  MC_confidence_alignment    → join table + substitution_audit (audit #3) ← alignment + sub context
Stage 9  confidence_validity_analysis → quadrants.md (high-conf incorrect for stakeholders) ← Level 1 narrative
```

**Substitution context:** checked at **Stage 7** for all substitutions (`substitution_audit.csv`); **Stage 9** surfaces the high-confidence incorrect subset for NHS stakeholders (`quadrants.md`). Stage 7 is the full technical audit; Stage 9 is the curated stakeholder view.

### What we are *not* claiming at stakeholder level
- That Whisper’s best arm generalises to all AVT vendors.
- That WER alone is enough (Level 1 puts MC error + confidence validity beside it).
- That Stage A/B numeric tables alone prove pipeline quality — **Level 2 is mainly qualitative MC and join review.**

---

## Clarifications (follow-ups)

### 1. Scale-up
`--consultations` (4 for audit) or `--all` / `--manifest`. Whisper-only: inference + `confidence_extraction_WP`. Shared: MC / metrics / validity.

**Full PriMock57 commands:**
```bash
python prepare_datasets.py <DATASET_DIR> --output_dir <OUT> --primock_channel both
python process_audio.py <DATASET_DIR> --csv_dir <OUT>/datasets --output_dir <OUT>
python run_case_study.py --manifest <OUT>/processed_audio/no_denoise_silero_filter_no_norm/primock57.csv \
  --channel patient --all --mc_mode both --align_mode graded --device cuda
```

**VAD control:** batch VAD in `configs.yaml` + `process_audio.py`; in-memory VAD in case study defaults **on** for `--primock_root`, **off** for `--manifest` (override with `--vad` / `--no_vad`).

### 2. Word-level vs concept-level MC error
- **Metric 2 (primary):** `(S+D)/N_mc` — `blood pressure` = **1**.
- **Metric 1 (optional):** `(S+D)/N_mc_word` — `blood pressure` = **2**.
- Keep **Wing MC-WER** via `calc_mc_wer` for Wing table comparability.

### 3. No named “MC-WER delta”
Dropped. When `--mc_mode both`, report **side-by-side** columns (MC-WER, concept MC error, entity count, AUROC, …). You compare in the table; no delta field.

### 4. `--mc_mode` is user-selectable
`segment` | `flat` | `both`. Production default can be `segment`. **4-file audit: `both`.**

### 5. What else to compare besides segment vs flat?
**Two optional pipeline forks:** `--mc_mode` and `--align_mode` (graded vs flat unit-cost join aligner). Graded is **not** Wing OG — Wing has no confidence join; Wing WER/MC-WER stay on jiwer regardless. Arms / word-vs-concept / SDI / quadrants are compared **inside** each combination.

---

## Case-study run (4 consultations first; same layout for `--all`)

IDs (audit): `day1_consultation01`, `day4_consultation06`, `day2_consultation09`, `day5_consultation02`.  
Audit flag: `--mc_mode both`.

Suggested layout:
```text
results/case_study_whisper/<run_id>/
  day1_consultation01/
    transcript_reference_normalised.txt
    transcript_hypothesis_normalised.txt
    word_confidence.csv
    reference_tagged_segment.csv / reference_tagged_flat.csv   # if mode includes each
    hypothesis_tagged_segment.csv / hypothesis_tagged_flat.csv
    mc_join_table_segment.csv / mc_join_table_flat.csv
    mc_concept_join_table_segment.csv / mc_concept_join_table_flat.csv
    substitution_audit_segment.csv / substitution_audit_flat.csv
    wer_summary.csv
  ...
  pooled/
    wer_mcwer_summary.csv         # pool + macro; per mode if both
    mc_mode_side_by_side.csv      # only if --mc_mode both
    mc_wer_decomposition.csv      # S/D/I
    arms_comparison.json
    word_vs_concept_conf.json
    results.json
    calibration_curve.png
    quadrants.md
```

---

## Expected case-study deliverables

1. **AUROC** for general word confidence and MC/concept confidence; **calibration curves**.
2. **Arms comparison** — AUROC for `conf_mean` vs `conf_last` vs `conf_first` (and concept `conf_min`).
3. **Segment vs flat** (when `both`) — **side-by-side** entity count, Wing MC-WER, concept MC error, AUROC (no delta metric).
4. **S / D / I proportions** for WER and Wing MC-WER.
5. **Pooled and macro** WER, Wing MC-WER, and concept-level MC error (Metric 2); optional word-level Metric 1.
6. **Qualitative** high-conf-incorrect (and optionally low-conf-correct) with surrounding ref/hyp context.

Plus built-in audits: (1) ref/hyp transcripts, (2) MC + UMLS category, (3) substitution contexts.

---

## Implementation order (when you approve execution)

1. Extract shared helpers out of `tier1_analysis.py` / `run_q1_pipeline.py` into the new named modules (no behaviour change). **Done** (whisper_logprob, stage modules).
2. Wire `run_case_study.py` with `--consultations` / `--all` / `--manifest` / `--channel` / `--mc_mode`. **Done.**
3. VAD via Wing `process_audio.AudioProcessor`; remove `silero_vad.py`; lazy SpeechBrain. **Done.**
4. Per-channel PriMock57 manifest in `prepare_primock57.py` (`--channel patient|doctor|both|mixed`). **Done.**
5. Fold Fix 2 + concept rollup into `MC_confidence_alignment.py`; fold Fix 1/3 into `MC_extraction` + `ASR_metrics` (Metric 2 primary; side-by-side when both).
6. Implement `confidence_validity_analysis.py` (AUROC, calibration, quadrants) per selected MC mode. **Done.**
7. Run 4-consultation audit; write a short results README under the run dir.
8. Full PriMock57: prepare → process_audio → `--manifest --all`.
9. Leave Wing OG `run.sh` path untouched; use `--primock_channel mixed` for legacy mixed-audio manifests.
