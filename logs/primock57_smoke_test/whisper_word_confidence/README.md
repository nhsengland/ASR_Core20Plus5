# Whisper-timestamped word-confidence smoke test

3-layer working log documenting how
[`linto-ai/whisper-timestamped`](https://github.com/linto-ai/whisper-timestamped)
derives word-level confidence, executed against the frozen 60 s PriMock57 clip
already used by the other smoke tests.

Plan: `/Users/ziyuan/.cursor/plans/whisper-timestamped_confidence_study_1e7b9ba5.plan.md`.

## Files

- `raw_output.json` - **Layer a**: full library output (`text`,
  `segments[]` with `tokens`, `avg_logprob`, `no_speech_prob`, `confidence`,
  `words[]` with `text`/`start`/`end`/`confidence`, plus `language`).
- `worked_example.md` - **Layer b**: walkthrough of one multi-token word
  ("I'm") showing the per-token to per-word aggregation, with the
  `ln(c_word)` and per-word-to-per-segment recomposition reverse-checks.
- `word_confidence.csv` - **Layer c**: per-word table with columns
  `word, start, end, confidence, segment_id, n_subtokens`.
- `run.log` - dependency versions (`pip show ...`) and full stdout/stderr of
  the run.

## Formula (the answer to "what is the confidence derived from?")

Per-word confidence is the geometric mean of the per-token probabilities for
the word's sub-tokens, after stripping trailing punctuation tokens by default:

```text
word_confidence = round( exp( mean( logprob[i] for i in word.tokens_no_punc ) ), 3 )
```

It is **not** last-token logprob, not min logprob, not a raw mean of
probabilities. `logprob[i]` is the model's per-step predicted-token logprob
(the same source that openai-whisper uses for `avg_logprob`).

Source citations in `whisper_timestamped/transcribe.py` (master branch line
numbers, current version 1.15.9):

- Efficient path (default), line 989:
  `timestamped_word["confidence"] = round_confidence(word_logprobs.mean().exp().item() if len(word_logprobs) else 0.0)`
- Naive path (`--naive`), line 1296:
  `word_confidence = word_logprobs.mean().exp().item()`
- Trailing-punctuation strip, lines 984 / 1288, gated by
  `include_punctuation_in_confidence` (default `False`, declared at line 89,
  documented at lines 143-148).
- Per-segment recomputation over all content non-punctuation tokens of the
  segment, lines 995 / 1319.
- Rounding, line 1796: `round_confidence(x) = round(x, 3)`.

## Per-token logprobs in the output? No.

The internal `logprobs` tensor exists during `_transcribe_timestamped_*`
(used at lines 970, 982, 986, 989, 1291-1295) but is discarded before
return. The output object exposes:

- segment: `id, seek, start, end, text, tokens` (ids, **including** Whisper
  timestamp tokens), `temperature, avg_logprob, compression_ratio,
  no_speech_prob, confidence, words[]`.
- word: `text, start, end, confidence`.

So Layer a here is the raw output as the library hands it back; we do not
patch the library. See plan section 1.2 for the rejected alternatives.

## Run

```bash
.venv310/bin/python scripts/whisper_word_confidence_smoke.py
```

ffmpeg is not installed in this dev environment, so the script loads the
audio via `soundfile` (`16 kHz mono float32`) and passes the NumPy array to
`whisper_timestamped.transcribe(...)`, which accepts
`Union[str, np.ndarray, torch.Tensor]`. The model is cached under
`.whisper_cache/` (gitignored).

### Versions (from `run.log`)

```text
python                : 3.10.14
torch                 : 2.8.0
openai-whisper        : 20250625
whisper-timestamped   : 1.15.9
tiktoken              : 0.13.0
dtw-python            : 1.7.4
device                : cpu
model                 : tiny
language              : en
```

Audio: `logs/primock57_smoke_test/torch28/day1_consultation01_doctor_first60s.wav`
(16 kHz mono PCM_16, 60 s, sha256 `9ba8623369aa4a9605a6ee1319f2f420e54c5e18f857773bdd27888e2b7c8df0`).

Output: 17 segments, 93 words, transcribe ran in ~1.1 s on CPU.

## Sanity-check outcome

The formula at line 989 is verified end-to-end in `worked_example.md` by
re-aggregating the per-word log-confidences of segment 2 with token-count
weights and recovering the segment-level confidence:

```text
weighted_mean( ln(c_word) over segment 2's 4 words, weighted by
non-punctuation sub-token count ) = -1.0504
exp(-1.0504) = 0.3498 -> rounds to 0.350
segment 2 confidence in raw_output.json = 0.350   match (within 3 dp)
```

## Caveats

- `n_subtokens` in `word_confidence.csv` is the raw count from
  `tokenizer.encode(" " + word_text)`, which **includes** any trailing
  punctuation token. The library's confidence formula averages over the
  non-punctuation subset only; see `worked_example.md` for the per-word
  breakdown.
- `segment["avg_logprob"]` is openai-whisper's window-level statistic and is
  repeated across all segments that share the same 30 s decode window
  (visible in `raw_output.json`: 6 / 6 / 5 segments share the same
  `avg_logprob` across the 3 windows). It is **not** strictly comparable to
  `ln(segment["confidence"])`, which is computed over only the content
  non-punctuation tokens of that single segment. See `worked_example.md`
  section 4.
- This run uses `model=tiny` for speed (per plan). The production pipeline
  in `configs.yaml` uses `openai/whisper-large-v3` via HuggingFace; if we
  later wire whisper-timestamped into the pipeline that would be a separate
  step (the formula is identical regardless of model size).

## Next steps (not done in this smoke)

- Decide whether to monkey-patch whisper-timestamped to attach the raw
  per-token `logprobs` to each word for downstream analyses (calibration,
  thresholding). Tracked separately - the plan explicitly skipped this.
- Decide whether to add `whisper-timestamped` to `requirements.txt` and
  expose it from `run_inference.py`. Tracked separately.
