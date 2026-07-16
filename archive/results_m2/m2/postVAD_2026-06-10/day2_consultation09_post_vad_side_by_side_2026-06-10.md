# day2_consultation09 post-VAD side-by-side (combo=VAD(filter,threshold=0.3)+whisper(condition_on_previous_text=False,no_speech_threshold=0.6,compression_ratio_threshold=2.4,logprob_threshold=-1.0,temperature=0))

> NOTE: word start timestamps are relative to VAD-filtered concatenated audio, not original wall-clock timeline.

## Phase 1 — early consult (phrase alignment on pre-trail hypothesis)

| Ref time | Reference (TextGrid) | Hypothesis (Whisper post-VAD) |
|----------|----------------------|-------------------------------|
| 18.2s–21.9s | Yes, uh, my name is Jack Armani. | Hello there, good afternoon, this is Jack. |
| 23.4s–26.3s | And my date of birth is | Hi there. |
| 27.5s–30.0s | twelve August nineteen fifty eight. | Yes, my name is Jack Armani and my date of birth is 12 August 1958. |
| 35.4s–36.3s | Yes, I am. | Yes, I am. |
| 48.2s–49.5s | <INAUDIBLE_SPEECH/> | Hi, so I woke up this morning and... |
| 52.0s–52.8s | Hello? | Hello. |
| 53.6s–63.0s | <INAUDIBLE_SPEECH/> Uh so <UNIN/> I'm a bit worried 'cause I woke up this morning, about an hour ago, and I couldn't move my left arm any more. | Hi, yes. |
| 67.8s–69.4s | Um. | So I'm a bit worried because I woke up this morning about an hour ago and I couldn't move my left arm anymore. |
| 70.8s–76.4s | Well like, I feel no pain but just, uh, can't move it. | Well, like, I feel no pain but just can't move it. |
| 82.1s–82.9s | Yes. | Yes. |

## Phase 2 — divergence point

| Ref time | Reference (TextGrid) | Hypothesis | Notes |
|----------|----------------------|------------|-------|
| 132.0s–138.4s | No, but um, I feel a bit of tingling on the left side of my face. | doing now? Okay, okay, I'm gonna go to the door, thank you. | Last substantive region before repeat trail |
| 138.4s–431.1s | *(remaining reference interval set)* |  ... | Post-VAD repeat-run length=0 |

## Phase 3 — medical concept rows

| Ref time | Reference (TextGrid) | Hypothesis (word-align) |
|----------|----------------------|-------------------------|
| 293.3s–300.7s | Um, I'm taking <UNIN/> Metformin losartan and Amlodipine. | See `day2_consultation09/mc_join_table_post.csv` for post-VAD aligned output |
