# Clean Whisper MC-confidence case-study pipeline

## Entrypoint

```bash
python run_case_study.py \
  --consultations day1_consultation01,day4_consultation06,day2_consultation09,day5_consultation02 \
  --mc_mode both \
  --align_mode graded \
  --device cuda
```

Full PriMock57 later: `--all`. Other datasets: prepare with Wing `prepare_datasets.py` / `process_audio.py`, then point `--primock_root` or extend the job discoverer.

## Stage modules

| File | Role |
|------|------|
| [`run_inference_WP.py`](run_inference_WP.py) | whisper-timestamped + anti-hallucination decoder + logprob capture + optional Silero VAD |
| [`confidence_extraction_WP.py`](confidence_extraction_WP.py) | `conf_mean` / `conf_last` / `conf_first` |
| Wing `dataset_prepare/custom_dataset.pre_process_transcript` | Ref/hyp normalisation |
| [`MC_extraction.py`](MC_extraction.py) | scispaCy `en_core_sci_lg` + UMLS; `--mc_mode segment\|flat\|both` |
| [`MC_confidence_alignment.py`](MC_confidence_alignment.py) | Graded/flat join, concept rollup, substitution audit |
| [`ASR_metrics.py`](ASR_metrics.py) | WER, Wing `calc_mc_wer`, Metric 1/2, S/D/I |
| [`confidence_validity_analysis.py`](confidence_validity_analysis.py) | AUROC, calibration PNG, quadrants |
| [`whisper_logprob.py`](whisper_logprob.py) / [`silero_vad.py`](silero_vad.py) | Shared helpers |

## Wing OG (unchanged)

`prepare_datasets.py`, `process_audio.py`, `run_inference.py`, `calculate_metrics.py`, `dataset_prepare/`

## Archive

Unused smoke/audit/legacy entrypoints live under [`archive/`](archive/README.md).

## AWS next step

1. Sync repo (including `archive/` if you want history; not required to run).
2. Ensure PriMock57 audio via git-lfs under `logs/primock57_smoke_test/primock57/`.
3. Install deps: `en_core_sci_lg`, scispaCy UMLS linker, `whisper-timestamped`, torch CUDA.
4. Run the 4-file command above with `--device cuda`.
5. Collect `results/case_study_whisper/<run_id>/pooled/` for Level 1 stakeholder pack.
