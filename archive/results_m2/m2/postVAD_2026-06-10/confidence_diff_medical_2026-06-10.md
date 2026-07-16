# Confidence Diff on Medical Concepts (combo=VAD(filter,threshold=0.3)+whisper(condition_on_previous_text=False,no_speech_threshold=0.6,compression_ratio_threshold=2.4,logprob_threshold=-1.0,temperature=0))

| Metric | Pre-VAD | Post-VAD |
|--------|---------|----------|
| n high-conf-wrong (sub, conf>0.9) | 17 | 0 |
| mean conf on substitution rows | 0.974 | 0.636 |
| n medical concepts aligned as sub | 17 | 1 |
