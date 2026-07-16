# NHS meeting notes — confidence and medical-concept nuances

Paste-ready bullets for the progress report. These separate **what Whisper confidence measures** from **what MC-WER / UMLS tagging measure**.

---

## 1. What word confidence is (and is not)

**What it is:** Per-word score from Whisper token log-probabilities (`exp(mean(logprob))`). It reflects how strongly the acoustic model preferred that token given the audio — an **acoustic certainty** signal, not clinical correctness.

**What it is not:**

- Not a probability that the word is clinically meaningful.
- Not calibrated to "risk of harm if wrong" (no Platt scaling or human audit loop in the current pipeline).
- Not comparable across different normalisation paths (raw vs Wing-normalised tokens attach confidence to different surface forms).

**Practical implication for NHS:** High confidence on a substitution (e.g. `Metformin` → `Yes.` at conf 0.98) means the model was acoustically sure of the wrong token — often because of **alignment drift** (repetition trails, chunk boundaries) rather than because confidence is "broken" for medical words specifically.

---

## 2. Confidence on medical concepts — key nuances

| Nuance | Detail |
|--------|--------|
| **Population** | Q1 join table is keyed on **reference** medical-concept words only. Insertions (spurious hyp words with no ref MC) do not appear as rows — so "confidence on medical concepts" is really "confidence on aligned hyp words where the ref was tagged medical". |
| **Multi-word concepts** | Reference `med_term` can span several words (e.g. `blood pressure`) but term-level MC-WER underscore-joins the entity string per ref word, which **inflates** substitution counts even when both words are correct. Word-level MC-WER (join-table S+D)/N is the fairer headline. |
| **Tagging noise** | UMLS-linked `med_term` values can include **non-clinical glue spans** when NER runs on flat unpunctuated text (see §3). Confidence is then computed on words whose "medical" label is itself artefactual. |
| **VAD + decoder** | Post-VAD runs with anti-hallucination settings greatly reduce repetition trails; confidence on MC rows shifts because the **alignment** improves, not because the confidence formula changed. |
| **Three arms** | `conf_mean`, `conf_last`, `conf_first` — all derived from the same token logprob tensor. Report AUROC for all three; they usually rank similarly but are not independent measures. |

**Suggested NHS wording:** *"Word confidence indicates acoustic model certainty on the transcribed token. It shows modest discrimination between correct and incorrect medical-word alignments in our sample, but high-confidence errors still occur — particularly under alignment stress (repetitions, long silences). Confidence should not be interpreted as clinical safety scoring without further calibration and human review."*

---

## 3. Nonsense medical concepts (shared upstream issue)

**Symptom:** `med_term` values like `alcohol okay`, `medication anymore`, `difficulties swallowing`.

**Cause:** scispaCy NER runs on the **entire** Wing-normalised transcript (lowercase, punctuation stripped). Turn boundaries disappear, so entity spans cross doctor/patient utterances. UMLS linker fuzzy-matches above 0.7 and passes the disease/medication/procedure TUI filter.

**Not caused by:** `transform_units` (only formats terms for jiwer). **Not introduced by our fork** — Wing `prepare_primock57` + `get_medical_term_stats` had the same flat-text pattern.

**Fix in this repo:** Segment-aware NER (per TextGrid interval / per Doctor–Patient turn) with punctuation kept until after extraction. Documented in `logs/mc_ner_segment_fix/README.md`.

---

## 4. Recommended report framing

1. **WER vs MC-WER gap** — explain term-level MC tokenisation + tagging noise; cite word-level MC-WER where available.
2. **Confidence** — acoustic signal, useful for triage/prioritisation research, not yet a deployed safety gate.
3. **Medical concept list** — treat UMLS-tagged terms as *noisy automatic labels*; segment-aware extraction reduces cross-boundary junk; optional follow-up: raise linker threshold, head-token clinical check.
4. **Inherited vs new** — flat NER limitation is OG Wing; segment fix and Q1 confidence join are our additions (documented in repo).
