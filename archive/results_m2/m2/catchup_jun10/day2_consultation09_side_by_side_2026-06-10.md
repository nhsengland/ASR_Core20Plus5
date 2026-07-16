# day2_consultation09 — patient channel side-by-side

Pre-VAD baseline · patient channel only · Whisper large-v3 greedy (`whisper_timestamped`).

**Headline:** after the real content ends (~hyp_idx 117), the model hallucinates **Yes.** ×**279** (through hyp_idx 396). Word alignment maps **Metformin → Yes.** at conf **0.978**.

## Phase 1 — early consult (phrase alignment on pre-trail hypothesis)

Greedy phrase alignment between TextGrid intervals and hypothesis *before* the Yes. trail.

| Ref time | Reference (TextGrid) | Hypothesis (Whisper) |
|----------|----------------------|----------------------|
| 18.2s–21.9s | Yes, uh, my name is Jack Armani. | Hello there, good afternoon, this is Jack. |
| 23.4s–26.3s | And my date of birth is | Hi there. |
| 27.5s–30.0s | twelve August nineteen fifty eight. | Yes, my name is Jack Armani, and my date of birth is 12 August 1958. |
| 35.4s–36.3s | Yes, I am. | Yes, I am. |
| 48.2s–49.5s | <INAUDIBLE_SPEECH/> | Hi, so I woke up this morning and... |
| 52.0s–52.8s | Hello? | Hello? |
| 82.1s–82.9s | Yes. | Yes. |

## Phase 2 — divergence (trail onset)

| Ref time | Reference (TextGrid) | Hypothesis (Whisper) | Notes |
|----------|----------------------|----------------------|-------|
| 132.0s–138.4s | No, but um, I feel a bit of tingling on the left side of my face. | **No, but I feel a bit of tingling on the left side of my face.** | Last substantive hyp phrase before trail |
| 138.4s–431.1s | *(+31 ref phrases: meds, allergies, family hx, alcohol, close-out)* | 🔴 **Yes. Yes. Yes. …** *(×279 words, hyp_idx 118–396)* | 🔴 **YES TRAIL** — model stops producing reference content |

## Phase 3 — medical concept row (alignment artefact)

| Ref time | Reference (TextGrid) | Hypothesis (word-align) | Notes |
|----------|----------------------|-------------------------|-------|
| 293.3s–300.7s | Um, I'm taking <UNIN/> Metformin losartan and Amlodipine. | **Yes.** | 🔴 **METFORMIN → Yes.** conf_mean=0.978; losartan & Amlodipine also → Yes. |

## Full pre-trail hypothesis (for context)

> Hello there, good afternoon, this is Jack. Hi there. Yes, my name is Jack Armani, and my date of birth is 12 August 1958. Yes, I am. Hi, so I woke up this morning and... Hello? Yes. So I'm a bit worried because I woke up this morning about an hour ago. Yes. Yes. And I couldn't move my left arm anymore. Well, like, I feel no pain, but just can't move it. Yes. No. No, it's really the first time. No, everything as usual. No. No. No, really. The arm feels fine, apart from me not being able to move it. No. No, but I feel a bit of tingling on the left side of my face.

## Key numbers for catch-up

- Yes. trail length: **279** consecutive tokens
- Trail starts at hyp_idx: **118**
- Reference audio continues ~**293 s** after last real hyp content
- High-confidence wrong medical rows (both consultations): see `high_conf_wrong_2026-06-10.md`
