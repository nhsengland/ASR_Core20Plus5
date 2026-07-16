# WER / mock-tagger MC-WER Diff (combo=VAD(filter,threshold=0.3)+whisper(condition_on_previous_text=False,no_speech_threshold=0.6,compression_ratio_threshold=2.4,logprob_threshold=-1.0,temperature=0))

| Consultation | WER pre | WER post | MC-WER pre (mock) | MC-WER post (mock) |
|--------------|---------|----------|---------------------|----------------------|
| day2_consultation09 | 0.838 | 0.198 | 1.000 | 0.250 |
| day1_consultation14 | 2.609 | 0.138 | 1.000 | 0.000 |

## UNIN/UNSURE Sensitivity (Post-VAD, same hypothesis)

| Consultation | WER (strict) | WER (inclusive) | MC-WER (strict) | MC-WER (inclusive) |
|--------------|--------------|-----------------|------------------|---------------------|
| day2_consultation09 | 0.198 | 0.209 | 0.250 | 0.250 |
| day1_consultation14 | 0.138 | 0.149 | 0.000 | 0.000 |
