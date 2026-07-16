# Stage 4 MC-WER blocker on macOS arm64

Wing's MC-WER metric (`calculate_metrics.calc_mc_wer`) depends on medical-concept tags
produced by `dataset_prepare.custom_dataset.get_medical_term_stats`, which in turn
requires `scispacy` + the `en_core_sci_lg` model + the UMLS linker.

## Why MC-WER is NA in the Stage 4 dependency table

- `scispacy` itself pulls `nmslib-metabrainz` (see Stage 2 attempt log) which fails
  to build a C++ extension on `osx-arm64` (`ModuleNotFoundError: No module named 'pybind11'`
  during the build process even with `--no-build-isolation`).
- Per Stage 4 instructions we do **not** retry compiling `nmslib`. We capture the
  state and put `NA` in the dependency comparison table.
- The Stage 3 wrapper uses a tiny `sys.modules` stub for `scispacy` /
  `scispacy.linking` / `spacy` so `dataset_prepare/custom_dataset.py` can be
  imported and `pre_process_transcript` can run. With this stub, the real scispacy
  package is unavailable, so `get_medical_term_stats` would raise on the first
  call (`spacy.load("en_core_sci_lg")`).

## Probe captured in this run

- stage     : `scispacy/spacy import`
- error_type: `ModuleNotFoundError`
- error_msg : `scispacy is the stubbed module (not the real PyPI package)`

## What this means for the dependency comparison

Because the medical-concept tags do not exist for either torch26 or torch28
predictions, MC-WER cannot be computed for either side. Both columns are
therefore `NA` in the dependency table, with the same reason. This means MC-WER
is not contributing evidence either way to the torch26 vs torch28 question;
it is genuinely blocked, not silently wrong.

For reference, Wing's predictions before Wing-normalisation are:

```
torch26 raw_prediction : "Hello. Hi. Can we stop? Yeah, okay. Hello. Good morning, sir. How can I help you this morning? Sorry to hear that. And when you say diarrhea, what do you mean by diarrhea? Do you mean you go into the toilet more often or are your stools more loose? Okay and how many times a day are you going? Let's say the last couple of days, six, seven times a day. And you mentioned is mainly watery. Have you noticed any other things like blood in your stools? Okay."
torch28 raw_prediction : "Hello. Hi. Can we stop? Yeah, okay. Hello. Good morning, sir. How can I help you this morning? Sorry to hear that. And when you say diarrhea, what do you mean by diarrhea? Do you mean you go into the toilet more often or are your stools more loose? Okay and how many times a day are you going? Let's say the last couple of days, six, seven times a day. And you mentioned is mainly watery. Have you noticed any other things like blood in your stools? Okay."
```

These are byte-identical (SHA-256 match), so on any deterministic MC-WER
implementation they would produce identical concept tag sets and therefore an
identical MC-WER value. The blocker is a local-environment build problem, not a
dependency-version-related signal.

## Path forward (Stage 5 candidate, not pursued here)

- Linux/AWS (Ubuntu 22.04+) where `pynini`, `scispacy`, and `nmslib-metabrainz`
  all have working pre-built wheels.
- macOS with `conda install -c conda-forge nmslib` and then the rest via pip,
  if a future user wants to try the conda route end-to-end. Out of scope here.
