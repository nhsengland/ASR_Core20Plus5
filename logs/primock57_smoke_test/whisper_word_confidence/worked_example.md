# Layer b - worked example: token to word aggregation

Source: `raw_output.json` produced by `scripts/whisper_word_confidence_smoke.py`
(model `tiny`, CPU, language `en`, library defaults).

The library's formula (linto-ai/whisper-timestamped, `whisper_timestamped/transcribe.py`):

```text
word_confidence = round( exp( mean(logprob[i] for i in word.tokens) ), 3 )
```

where `logprob[i]` is the model's per-step predicted-token logprob (the same
quantity used by Whisper for `avg_logprob`). With the default
`include_punctuation_in_confidence=False`, trailing punctuation tokens are
stripped from `word.tokens` before the mean is taken.

Citations (master branch line numbers):

- Per-word, efficient path: line 989
  `timestamped_word["confidence"] = round_confidence(word_logprobs.mean().exp().item() ... )`
- Per-word, naive path: line 1296
  `word_confidence = word_logprobs.mean().exp().item()`
- Trailing-punctuation strip: lines 984 / 1288 (controlled by `include_punctuation_in_confidence`, default `False`, line 89)
- Per-segment recomputation: lines 995 / 1319
  `segment["confidence"] = round_confidence(torch.cat(segment_logprobs).mean().exp().item())`
- Rounding: line 1796 `round_confidence(x) = round(x, 3)`

## 1. Chosen segment and word

From `raw_output.json`, segment id 2 ("I'm sure you stop."):

```text
segment.text                : " I'm sure you stop."
segment.tokens (with ts)    : [50714, 286, 478, 988, 291, 1590, 13, 50764]
segment.tokens (content)    : [286, 478, 988, 291, 1590, 13]
decoded pieces (content)    : [' I', "'m", ' sure', ' you', ' stop', '.']
segment.avg_logprob         : -0.666781   (Whisper's window-level statistic)
segment.confidence (c_seg)  :  0.350
ln(c_seg)                   : -1.049822
```

Tokens at the start/end (`50714`, `50764`) are Whisper timestamp tokens
(`>= tokenizer.timestamp_begin = 50364`) and are not part of the content.
`segment["tokens"]` includes them since openai-whisper 20230306, but the
confidence average runs only over the content slice (the library's `logprobs`
tensor in `transcribe.py` is the per-step logprobs for the content tokens of
the segment).

The first word in this segment:

```text
word.text         : "I'm"
word.start, .end  :  6.84, 6.94
word.confidence   :  0.350   (= c_word)
ln(c_word)        : -1.049822
```

Re-tokenising `" I'm"` with the Whisper tokenizer (`whisper.tokenizer.get_tokenizer(...)`):

```text
sub-token ids     : [286, 478]
decoded pieces    : [' I', "'m"]
n_subtokens       : 2  (none are trailing punctuation, so all 2 are averaged)
```

The sub-token ids match the first two content tokens of `segment.tokens`,
which is the slice that the library averaged for this word.

## 2. Formula applied

The library computed:

```text
c_word("I'm") = exp( ( logprob(286 | ctx) + logprob(478 | ctx) ) / 2 )
              = 0.350
```

Therefore:

```text
mean_logprob_for_"I'm" = ln(0.350) = -1.0498
```

So the sum `logprob(286 | ctx) + logprob(478 | ctx) = -2.0996` (give or take
rounding to 3 dp on the confidence).

We cannot read the two individual per-token logprobs back from the output
object (the per-token `logprobs` tensor is created internally at lines
970-989 of `transcribe.py` but is not exposed - see plan section 1.2). The
per-word `confidence` IS that average, in `exp` space.

## 3. Sanity check: per-word confidences recompose to per-segment confidence

The library uses the same `logprobs` tensor for both the per-word average and
the per-segment average (lines 989, 995). So a token-weighted mean of the
per-word log-confidences should equal the per-segment log-confidence (up to
the 3-dp rounding the library applies).

For segment 2, the per-word values from `raw_output.json` are:

| word    | c_word | n_tok_used | ln(c_word) | n_tok_used * ln(c_word) |
| ------- | ------ | ---------- | ---------- | ----------------------- |
| `I'm`   | 0.350  | 2          | -1.0498    | -2.0996                 |
| `sure`  | 0.128  | 1          | -2.0554    | -2.0554                 |
| `you`   | 0.991  | 1          | -0.00904   | -0.00904                |
| `stop.` | 0.337  | 1          | -1.0879    | -1.0879                 |

`n_tok_used` is the count of non-punctuation sub-tokens that contributed to
that word's mean (e.g. `stop.` re-tokenises to `[' stop', '.']` = 2 raw
sub-tokens, but the trailing `.` is stripped per
`include_punctuation_in_confidence=False`, so only `' stop'` contributes).

```text
sum_i n_i * ln(c_i)   = -2.0996 + -2.0554 + -0.00904 + -1.0879  = -5.2519
sum_i n_i             =  2 + 1 + 1 + 1                          =  5
weighted_mean_logprob = -5.2519 / 5                             = -1.0504
exp(weighted_mean)    = exp(-1.0504)                            =  0.3498
rounded to 3 dp                                                 =  0.350
```

Library's `segment.confidence` from `raw_output.json`: **0.350**. Match
(within the 3-dp rounding the library applies to each per-word value).

This is the cleanest end-to-end verification of the formula we can get
without instrumenting the library to dump the raw per-token logprobs:
per-word confidences are exactly the per-token `mean.exp()` over their
sub-tokens (lines 989 / 1296), and recompose, with token-count weighting, to
the per-segment confidence (line 1319).

## 4. Note on `segment.avg_logprob` vs `ln(c_seg)`

These two quantities are not directly comparable on the same population:

- `segment.avg_logprob = -0.6668` comes from openai-whisper's decoding loop
  (`whisper/decoding.py`) and is a window-level mean over **all** decoded
  tokens in the 30-second window (including timestamp tokens, special
  tokens, and punctuation). The same value `-0.6668` is repeated on
  segments 0-5 in `raw_output.json` because they share one decode window.
- `ln(c_seg) = -1.0498` is whisper-timestamped's per-segment mean over
  **content, non-punctuation** sub-tokens of that one segment only
  (lines 993-995 of `transcribe.py`).

So the `-0.383` gap is expected and not a sanity-check failure - the two
averages cover different token populations. The number to trust for word
confidence is what `transcribe.py` builds at line 989 / 1296.
