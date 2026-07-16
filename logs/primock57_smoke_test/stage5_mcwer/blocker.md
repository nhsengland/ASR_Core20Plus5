# Stage 5 MC-WER / UMLS — blocked on macOS arm64 (single disciplined attempt)

## Goal

Run Wing’s `get_medical_term_stats` + `calc_mc_wer` (`calculate_metrics.py`) on the same frozen 60 s PriMock57 sample using Wing-normalised reference and prediction text.

## Attempt 1 (2026-05-11): conda-forge `nmslib` into existing micromamba env

**Command:**

```bash
export MAMBA_ROOT_PREFIX="$PWD/.conda_envs"
./.micromamba/bin/micromamba install -n asr-pynini-test-py310 -c conda-forge nmslib -y
```

**Result:** solver failure — **`nmslib` has no build for osx-arm64 on conda-forge** (package effectively unavailable for this platform).

```
error    libmamba Could not solve for environment specs
    The following package could not be installed
    └─ nmslib =* * does not exist (perhaps a typo or a missing channel).
```

## Prior context (Stage 4)

`pip install scispacy` on macOS arm64 pulls **`nmslib-metabrainz`**, which **builds from source** and fails with C++/linker errors (`pybind11` / `fstfarscript` class of failures). Stage 4 did **not** retry that build per instructions.

## Conclusion

| Item | Status |
|---|---|
| `spacy` + `en_core_sci_lg` | Not installed in this attempt (blocked upstream) |
| `scispacy` + UMLS linker | Not runnable without `nmslib` / `nmslib-metabrainz` |
| Wing `calc_mc_wer` on real concept tags | **Not executed** — would require inventing or hand-pasting medical concept columns, which is explicitly forbidden |

## Recommended next step

Run MC-WER on **Linux x86_64 or arm64** (Ubuntu 22.04+), or **Docker (Linux)**, where `nmslib` / `nmslib-metabrainz` wheels or conda packages exist and `pip install scispacy` succeeds. Then:

1. `python -m spacy download en_core_sci_lg` (or equivalent URL).
2. Build a **one-row** `pandas.DataFrame` with columns `label`, `norm_pred` (both Wing-normalised strings from `wing_faithful/metrics.json` or manifest).
3. Call `dataset_prepare.custom_dataset.get_medical_term_stats` twice: `source_column='label', column_prefix=''` then merge with `source_column='norm_pred', column_prefix='pred_'` (Wing’s `calc_dataset` only tags predictions; reference `med_*` columns normally come from `Audio_Processor` — for a minimal row, run tagging on `label` first with empty prefix).
4. Import `calc_mc_wer` from `calculate_metrics` and print results for torch26 vs torch28 (identical text ⇒ identical MC-WER once the stack runs).

## No diagnostic fake MC-WER

Per Stage 5 instructions, no hand-written `med_terms` / `pred_med_terms` strings were used as a substitute for Wing’s linker output.
