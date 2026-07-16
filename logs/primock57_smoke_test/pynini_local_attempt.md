# Stage 2 — NeMo / pynini local restoration attempt

Timeboxed attempt to determine whether Wing's full NeMo/pynini text-normalisation path can be installed and exercised on this Mac in a separate Conda-style environment, **without touching** the existing `.venv310` (torch 2.8) and `.venv310-torch26` (torch 2.6) venvs that backed the Stage 1 partial reproducibility check.

## 1. Where pynini is used in Wing's repo

| File | Line(s) | Role |
|---|---|---|
| `requirements.txt` | 27 | declares `nemo_text_processing>=1.1.0` (transitively pulls `pynini`) |
| `dataset_prepare/custom_dataset.py` | 23-24, 99-100 | top-level `from nemo_text_processing... import InverseNormalizer, Normalizer`; instantiates `itn = InverseNormalizer(lang='en')` and `tn = Normalizer(lang='en', input_case='cased')` at import time |
| `dataset_prepare/prepare_primock57.py`, `prepare_TORGO.py`, `prepare_SPMIR.py` | (top) | only silence the NeMo logger; effective dependency is via `custom_dataset.py` |
| `calculate_metrics.py` | 163 | uses `BasicTextNormalizer` from `transformers` (no pynini) |
| `calculate_semantic.py`, `process_audio.py` | scattered | unrelated `normalize()` calls (`F.normalize`, `librosa.util.normalize`) |

**Implication:** pynini / NeMo is required for **preprocessing** (text normalisation + inverse text normalisation inside `custom_dataset.py`) and therefore blocks `run_inference.py` at import time, because `run_inference.py` imports `dataset_prepare.custom_dataset` which loads NeMo at module level. It is **not** required by the WER/CER metric path itself; `calculate_metrics.py` uses the transformers `BasicTextNormalizer`. MC-WER (in this repo's plan) is a separate add-on that would need scispaCy/UMLS, but the immediate blocker is the import-time NeMo crash.

## 2. Local system inventory

| Item | Value |
|---|---|
| OS | macOS 26.0 (BuildVersion 25A8353) |
| Architecture | `arm64` (Apple Silicon) |
| Shell | `/bin/zsh` (zsh 5.9) |
| `conda` | not installed |
| `mamba` | not installed |
| `micromamba` | not installed (will install via Homebrew) |
| `brew` | `/opt/homebrew/bin/brew`, Homebrew 5.1.9 |
| `pyenv` Python 3.10 | `3.10.14` (used by both Stage 1 venvs) |
| Repo HEAD | `45580aa update REAMDE. Fix typos` |

**Note on conda variant choice.** The user-requested "Conda/Mamba route" requires a conda implementation. None was present, so installing the lightest reversible variant — `micromamba` (a single static C++ binary that speaks the conda/mamba command surface, no shell init, no global config). This avoids the cost/risk of a full Miniforge install and keeps the change easy to undo (`brew uninstall micromamba && rm -rf ~/micromamba`).

## 3. Commands attempted (chronological)

| # | Command | Result | Note |
|---|---|---|---|
| 1 | `brew install micromamba` | FAIL (sandbox-only; not actually used) | Sandbox blocked writes to `/opt/homebrew`. Switched to in-workspace install instead. |
| 2 | `mkdir -p .micromamba/bin && curl -fsSL https://micro.mamba.pm/api/micromamba/osx-arm64/latest \| tar -xvj -C .micromamba bin/micromamba` | OK | micromamba 2.6.0 single binary, fully workspace-local. |
| 3 | `MAMBA_ROOT_PREFIX=$PWD/.conda_envs ./.micromamba/bin/micromamba create -n asr-pynini-test-py310 -c conda-forge python=3.10 pynini openfst -y` | FAIL on first try | libmamba tried `~/.cache/conda` and `~/.conda/environments.txt`. |
| 4 | Same with `XDG_CACHE_HOME` and `CONDA_PKGS_DIRS`/`MAMBA_PKGS_DIRS` redirected to workspace; allowed registry write to `~/.conda/environments.txt` | OK | Solver picked `pynini 2.1.7` + `openfst 1.8.4` from conda-forge for `osx-arm64` cleanly. |
| 5 | `python -c "import pynini; print(pynini.__version__)"` | OK -> `2.1.7` | First import hurdle cleared without source-build. |
| 6 | `python -m pip install "nemo_text_processing>=1.1.0"` | FAIL | `nemo_text_processing 1.1.0` hard-pins `pynini==2.1.6.post1`; pip tried to build pynini from source and failed with `ld: library 'fstfarscript' not found`. |
| 7 | `micromamba search -c conda-forge pynini --platform osx-arm64` | OK | conda-forge has `pynini 2.1.6.post1` (24 builds for osx-arm64). |
| 8 | `micromamba install -n asr-pynini-test-py310 -c conda-forge "pynini=2.1.6.post1" openfst -y` | OK | Downgraded pynini in 1 s. |
| 9 | `python -m pip install --no-build-isolation "nemo_text_processing==1.1.0"` | OK | Pip accepted the conda-installed pynini and skipped the source build. Pulled `transformers 5.8.0`, `tokenizers 0.22.2`, `pandas`, `inflect`, `cdifflib`, etc. |
| 10 | `python logs/primock57_smoke_test/test_pynini_nemo.py` | OK | See section 4. |

The full session log of import + normalisation is at [test_pynini_nemo_output.txt](test_pynini_nemo_output.txt) and the script at [test_pynini_nemo.py](test_pynini_nemo.py).

## 4. Result

Both top-level imports succeeded and Wing's exact `Normalizer` + `InverseNormalizer` pair (the same construction used in `dataset_prepare/custom_dataset.py:99-100`) ran on the requested tiny medical example.

```
pynini               : OK (2.1.6.post1)
nemo_text_processing : OK (1.1.0)

Imported InverseNormalizer + Normalizer in 1.54 s
Built  InverseNormalizer + Normalizer in 11.16 s   (one-off grammar compilation)

Forward (text -> spoken form), Normalizer.normalize:
  in : 'Patient takes 5 mg aspirin.'
  out: 'Patient takes five milligrams aspirin.'   (0.01 s)

Inverse (spoken -> written), InverseNormalizer.inverse_normalize:
  in : 'patient takes five milligram aspirin'
  out: 'patient takes 5 mg aspirin'                (0.01 s)
```

Forward TN expanded `5 mg` -> `five milligrams` (NeMo TN auto-pluralises). Inverse ITN compressed `five milligram` -> `5 mg` and normalised case/punctuation. Both behave as expected for the medical text-normalisation use case Wing's pipeline relies on.

## 5. Decision summary

| Question | Answer |
|---|---|
| Did `pynini` install? | YES, via `conda-forge` (`pynini=2.1.6.post1`). Pip wheel build is **still broken** locally (same `fst/util.h` / `fstfarscript` linker errors), but conda-forge bypasses that entirely. |
| Did `nemo_text_processing` install? | YES (`1.1.0`), pip-installed against the conda-built pynini using `--no-build-isolation`. |
| Did Wing's normalisation function run on a tiny example? | YES — both forward `Normalizer` and `InverseNormalizer` produced sensible output on `"Patient takes 5 mg aspirin."` and `"patient takes five milligram aspirin"`. |
| Is full Wing-pipeline replication therefore feasible locally? | **In principle yes**, gated only on validating `dataset_prepare/custom_dataset.py` import inside this env (which now satisfies the NeMo / pynini requirement) and on resolving any other downstream pins (`scispaCy` + UMLS for MC-WER, SoX for `mix_audio.sh`). Those are out of scope for Stage 2. |

## 6. Reproduction recipe (in-workspace, leaves Stage 1 venvs untouched)

```bash
cd /Users/ziyuan/Documents/ASR_Core20Plus5

# 1) one-off: install micromamba into the workspace
mkdir -p .micromamba/bin
curl -fsSL "https://micro.mamba.pm/api/micromamba/osx-arm64/latest" \
  | tar -xvj -C .micromamba bin/micromamba

# 2) workspace-local conda root + cache
export MAMBA_ROOT_PREFIX="$PWD/.conda_envs"
export XDG_CACHE_HOME="$PWD/.conda_envs/.cache"
export CONDA_PKGS_DIRS="$PWD/.conda_envs/pkgs"
export MAMBA_PKGS_DIRS="$PWD/.conda_envs/pkgs"

# 3) create env with the EXACT pynini version that nemo_text_processing 1.1.0 wants
./.micromamba/bin/micromamba create -n asr-pynini-test-py310 -c conda-forge \
  python=3.10 "pynini=2.1.6.post1" openfst -y

# 4) install nemo_text_processing on top, reusing conda's pynini (no source build)
.conda_envs/envs/asr-pynini-test-py310/bin/python -m pip install \
  --no-build-isolation "nemo_text_processing==1.1.0"

# 5) smoke test
.conda_envs/envs/asr-pynini-test-py310/bin/python \
  logs/primock57_smoke_test/test_pynini_nemo.py
```

To clean up entirely:

```bash
rm -rf .conda_envs .micromamba
```

This does **not** touch `.venv310` or `.venv310-torch26`.

## 7. Limitation

- This proves only that `pynini` + `nemo_text_processing` install and run on this Mac. It does **not** yet exercise Wing's `dataset_prepare/custom_dataset.py` end-to-end (`run_inference.py` import path), and does not address other downstream blockers in Wing's pipeline, namely:
  - `scispaCy` + UMLS for MC-WER,
  - SoX for `mix_audio.sh` doctor+patient mixing,
  - any pinned dataset preparation utilities.
- The pip pin `nemo_text_processing>=1.1.0` in Wing's `requirements.txt` resolves to exactly `1.1.0` today (the only version on PyPI). If NVIDIA publishes a newer release with a different pynini pin, the recipe above will need a matching conda update.
- The conda env adds ~700 MB on disk under `.conda_envs/` (graphviz + GTK pulled in by pynini's package metadata). This is not optimal but is acceptable for a sanity-check env.

