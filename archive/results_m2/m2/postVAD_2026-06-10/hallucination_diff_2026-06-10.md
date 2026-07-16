# Hallucination Diff (combo=VAD(filter,threshold=0.3)+whisper(condition_on_previous_text=False,no_speech_threshold=0.6,compression_ratio_threshold=2.4,logprob_threshold=-1.0,temperature=0))

| Metric | day2_09 pre | day2_09 post | day1_14 pre | day1_14 post |
|--------|-------------|--------------|-------------|--------------|
| Yes./repeat trail length | 279 | 0 | 2340 | 0 |
| Trail start (hyp_idx) | 118 | None | 443 | None |
| n_distinct_repeats | 7 | 0 | 6 | 0 |
| Audio duration (s) | 432.240 | 138.376 | 604.680 | 249.812 |
