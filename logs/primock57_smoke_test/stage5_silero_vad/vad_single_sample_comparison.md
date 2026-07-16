# Silero VAD single-sample comparison (60 s PriMock57 doctor)

Baseline wav: `logs/primock57_smoke_test/torch28/day1_consultation01_doctor_first60s.wav`
VAD wav: `logs/primock57_smoke_test/stage5_silero_vad/day1_consultation01_doctor_first60s_vad_filtered.wav`

| condition | audio_sha256 | duration_s | inference_time_s | prediction_sha256 | WER_Wing | CER_Wing | semantic_cosine | BERTScore_precision | BERTScore_recall | BERTScore_F1 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_audio | 9ba8623369aa4a9605a6ee1319f2f420e54c5e18f857773bdd27888e2b7c8df0 | 60.0 | 71.826391 | 54608412e6eae962a22c67163cae4a821d90883d3a43147de00c3641355450aa | 0.26548672566371684 | 0.2271062271062271 | 0.945138692855835 | 0.8530749678611755 | 0.7018294334411621 | 0.7768115401268005 | frozen torch28 slice; Whisper-medium chunk inference |
| silero_vad_filter | c8d212d7243bea887bde2c1783b16eabaa68cd1e63eb15105b76d7631ed0e4a5 | 25.038 | 51.090856 | d7f36f348081904a350ab9748d1252b7376bfec960a90c3b66bb6eedc3b7be45 | 0.3008849557522124 | 0.2893772893772894 | 0.9056510925292969 | 0.8482254147529602 | 0.6244059205055237 | 0.7345348596572876 | VAD filter output |
