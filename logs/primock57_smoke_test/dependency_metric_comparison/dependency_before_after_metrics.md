# torch 2.6 vs torch 2.8 — extended dependency metric comparison

Same minimal PriMock57 smoke-test input (60 s `day1_consultation01_doctor`).

| metric | torch26_value | torch28_value | delta | identical_or_changed | text_basis | notes |
|---|---|---|---|---|---|---|
| audio_sha256 | 9ba8623369aa4a9605a6ee1319f2f420... | 9ba8623369aa4a9605a6ee1319f2f420... | NA | identical | binary | 60s trimmed wav, 16 kHz mono |
| raw_reference_sha256 | e18fde9bf9c4fd15ba4db594eb0b4515... | e18fde9bf9c4fd15ba4db594eb0b4515... | NA | identical | TextGrid intervals up to 60s | same source TextGrid for both runs |
| prediction_sha256 | 72833ac64110f424f2cc0b691d54015d... | 72833ac64110f424f2cc0b691d54015d... | NA | identical | Whisper-medium raw output | Whisper-medium deterministic on CPU |
| WER_raw | 0.452174 | 0.452174 | 0.000000 | identical | raw |  |
| CER_raw | 0.321203 | 0.321203 | 0.000000 | identical | raw |  |
| WER_fallback_normalised | 0.258929 | 0.258929 | 0.000000 | identical | whisper_normalizer.EnglishTextNormalizer | Stage 1 fallback normaliser |
| CER_fallback_normalised | 0.235401 | 0.235401 | 0.000000 | identical | whisper_normalizer.EnglishTextNormalizer | Stage 1 fallback normaliser |
| WER_Wing_normalised | 0.265487 | 0.265487 | 0.000000 | identical | Wing pre_process_transcript | Stage 3/4 Wing normaliser |
| CER_Wing_normalised | 0.227106 | 0.227106 | 0.000000 | identical | Wing pre_process_transcript | Stage 3/4 Wing normaliser |
| MC_WER_overall | NA | NA | NA | NA | scispacy UMLS-tagged terms (NOT computed) | NA — scispacy/UMLS blocker on osx-arm64; see stage4_mcwer_blocker.md |
| MC_WER_disease | NA | NA | NA | NA | scispacy UMLS-tagged terms (NOT computed) | NA — scispacy/UMLS blocker on osx-arm64; see stage4_mcwer_blocker.md |
| MC_WER_medication | NA | NA | NA | NA | scispacy UMLS-tagged terms (NOT computed) | NA — scispacy/UMLS blocker on osx-arm64; see stage4_mcwer_blocker.md |
| MC_WER_procedure | NA | NA | NA | NA | scispacy UMLS-tagged terms (NOT computed) | NA — scispacy/UMLS blocker on osx-arm64; see stage4_mcwer_blocker.md |
| semantic_similarity_cosine | 0.945139 | 0.945139 | 0.000000 | identical | Wing pre_process_transcript | SentenceTransformer('all-roberta-large-v1') cosine on L2-norm |
| BERTScore_precision | 0.853075 | 0.853075 | 0.000000 | identical | Wing pre_process_transcript | bert_score.score(lang='en', rescale_with_baseline=True) |
| BERTScore_recall | 0.701829 | 0.701829 | 0.000000 | identical | Wing pre_process_transcript | bert_score.score(lang='en', rescale_with_baseline=True) |
| BERTScore_f1 | 0.776812 | 0.776812 | 0.000000 | identical | Wing pre_process_transcript | bert_score.score(lang='en', rescale_with_baseline=True) |
| inference_time_s | 36.463480 | 36.488276 | -0.024796 | changed (timing noise) | n/a | wall-clock CPU; expected run-to-run noise |
| RTF | 0.607725 | 0.608138 | -0.000413 | changed (timing noise) | n/a | inference_time_s / 60s |
