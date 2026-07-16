# Archive — code not used by the current case-study pipeline

Moved here so the repo root stays focused on Wing OG modules + the clean Whisper case-study pipeline.

## Layout

| Path | Contents |
|------|----------|
| `legacy_pipelines/` | Earlier integrated entrypoints: `tier1_analysis.py`, `run_q1_pipeline.py`, `analyse_q1.py`, `timing_probe.py` |
| `scripts/` | Smoke tests, retrofit rejoin scripts, alignment audits, VAD/confidence experiments |
| `experiment_logs/` | Tier-1 / Fix notes / standalone MC-WER logs (`primock57_tier1`, simcost/segment READMEs, etc.) |
| `results_m2/` | M2 catch-up / post-VAD / mc_fixes result trees |

## Still live at repo root (do not archive)

- Wing OG: `prepare_datasets.py`, `process_audio.py`, `run_inference.py`, `calculate_metrics.py`, `calculate_semantic.py`, `dataset_prepare/`
- Clean pipeline: `run_case_study.py`, `run_inference_WP.py`, `confidence_extraction_WP.py`, `MC_extraction.py`, `MC_confidence_alignment.py`, `ASR_metrics.py`, `confidence_validity_analysis.py`, `whisper_logprob.py`
- Data clone used by the case study: `logs/primock57_smoke_test/primock57/` (TextGrids + audio)

## Restoring

Move a file back to its original path if you need an offline A/B that the clean pipeline no longer exposes as a stage.
