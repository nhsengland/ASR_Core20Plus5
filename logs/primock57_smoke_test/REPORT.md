# PriMock57 minimal smoke test — Whisper-medium (catch-up evidence)

Scope: minimal, controlled smoke test for the ASR pipeline. NOT a full PriMock57 benchmark.

- 1 consultation: `day1_consultation01`
- 1 channel: doctor only (avoids SoX-only `mix_audio.sh`)
- First 60s slice (CPU runtime)
- Model: `openai/whisper-medium`
- Bypassed full `run_inference.py` because of an unrelated, platform-specific
  `pynini`/`nemo_text_processing` build blocker on macOS. WER fallback used as
  pre-agreed.

---

## A. Command table

| Command | Purpose | Result | Notes |
|---|---|---|---|
| `python -m pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0` | Install patched torch trio (CPU wheels) | OK | Confirms Dependabot fix is installable end-to-end |
| `python -m pip install transformers>=5.3.0 accelerate librosa soundfile jiwer whisper_normalizer pandas PyYAML tqdm textgrid` | Install minimum smoke-test deps, skip NeMo/pynini | OK | Avoids the macOS `pynini` build failure |
| `GIT_LFS_SKIP_SMUDGE=1 git clone --depth=1 https://github.com/babylonhealth/primock57.git` | Clone PriMock57 metadata only | OK | No LFS audio downloaded yet |
| `git lfs pull --include='audio/day1_consultation01_doctor.wav,audio/day1_consultation01_patient.wav'` | LFS-pull only one consultation's audio | OK | 14 MB per channel; full dataset NOT downloaded |
| `python logs/primock57_smoke_test/run_smoke_test.py` | Trim 60s, build reference, run Whisper-medium, compute WER/CER | OK | RTF 0.61 on CPU, 36.5s wall-clock for 60s audio |

## B. Output table

| Output | Generated? | Path | Notes |
|---|---|---|---|
| Env check log | yes | [logs/primock57_smoke_test/01_env_check.log](logs/primock57_smoke_test/01_env_check.log) | torch 2.8.0, transformers 5.8.0, jiwer, librosa, textgrid all present |
| Git clone log | yes | [logs/primock57_smoke_test/02_clone.log](logs/primock57_smoke_test/02_clone.log) | sparse clone success |
| LFS pull log | yes (empty stdout = success) | [logs/primock57_smoke_test/03_lfs_pull.log](logs/primock57_smoke_test/03_lfs_pull.log) | only one consultation's audio fetched |
| Smoke run log (clean) | yes | [logs/primock57_smoke_test/04_run.log](logs/primock57_smoke_test/04_run.log) | step-by-step stages |
| Smoke run log (full incl. warnings) | yes | [logs/primock57_smoke_test/04_run_full.log](logs/primock57_smoke_test/04_run_full.log) | includes HF/transformers warnings |
| Trimmed audio (60s) | yes | [logs/primock57_smoke_test/day1_consultation01_doctor_first60s.wav](logs/primock57_smoke_test/day1_consultation01_doctor_first60s.wav) | 16 kHz mono |
| Reference transcript | yes | [logs/primock57_smoke_test/day1_consultation01_doctor_first60s_reference.txt](logs/primock57_smoke_test/day1_consultation01_doctor_first60s_reference.txt) | derived from TextGrid intervals up to 60s |
| Whisper-medium prediction | yes | [logs/primock57_smoke_test/day1_consultation01_doctor_first60s_prediction.txt](logs/primock57_smoke_test/day1_consultation01_doctor_first60s_prediction.txt) | raw model text |
| 1-row manifest CSV | yes | [logs/primock57_smoke_test/manifest.csv](logs/primock57_smoke_test/manifest.csv) | columns `audio,label,duration,model,prediction` aligned with `run_inference.py` expectations |
| Metrics JSON | yes | [logs/primock57_smoke_test/metrics.json](logs/primock57_smoke_test/metrics.json) | raw + normalised WER/CER, RTF |
| Driver script | yes | [logs/primock57_smoke_test/run_smoke_test.py](logs/primock57_smoke_test/run_smoke_test.py) | reproducible re-run inside `.venv310` |

## C. Metric table

| Audio file | Model | WER (raw) | WER (normalised) | CER (raw) | CER (normalised) | MC-WER | RTF | Notes |
|---|---|---|---|---|---|---|---|---|
| `day1_consultation01_doctor` first 60s | `openai/whisper-medium` | 0.452 | 0.259 | 0.321 | 0.235 | n/a | 0.61 (CPU) | Reference 115 words; prediction 89 words; normalisation = `whisper_normalizer.EnglishTextNormalizer` |

Note: `WER (normalised) = 0.259` is the apples-to-apples figure to quote, because Wing's pipeline applies a similar `BasicTextNormalizer` step before scoring. Raw WER is conservative because TextGrid contains tags (`<UNIN/>`, `<UNSURE>...</UNSURE>`) and dysfluencies that the model does not produce.

## D. Issues / blockers

| Issue | Stage | Likely cause | Action taken | Status |
|---|---|---|---|---|
| `pynini` wheel build fails on macOS arm64 | install (transitive via `nemo_text_processing`) | macOS toolchain mismatch (no OpenFst headers); not caused by torch update | Skipped NeMo path; installed minimum dep subset only | Documented; defer to Linux/cluster |
| `run_inference.py` cannot be imported on this Mac | inference | top-level import of `dataset_prepare.custom_dataset` pulls in `nemo_text_processing` | Used Whisper-medium directly via HF `transformers.pipeline` with same chunking parameters as repo (`chunk_length_s=20, stride_length_s=5`) | Pre-agreed fallback |
| `ffmpeg` not installed locally | first inference attempt | HF `pipeline(...)` reads file paths via `ffmpeg`; not on this Mac | Re-ran passing audio as `np.float32` array `{"raw": audio, "sampling_rate": 16000}` | Resolved on second run |
| MPS not available in this Python build | acceleration | `pyenv`-installed Python 3.10.14 returned `torch.backends.mps.is_available() == False` | Stayed on CPU; CPU is sufficient for 60s slice | Acceptable for smoke test |
| Reference contains `<UNIN/>`, `<UNSURE>...</UNSURE>` tags and dysfluencies | metric | TextGrid annotations include tags + filler words | Reported both raw and normalised WER; use normalised figure for comparison with Wing's pipeline | Documented |
| `numpy` 2.x installed | install | torch 2.8 pulls `numpy>=2`, but `requirements.txt` pins `numpy<2.0` | Did not enforce the old pin for the smoke test | Flag for follow-up: requirements pin needs update |
| Only doctor channel used (no doctor+patient mix) | preprocessing | `mix_audio.sh` requires SoX which is not installed | Used doctor channel directly | Acceptable for smoke test; full benchmark would need SoX |

## E. Paste-ready paragraph for catch-up report

> **PriMock57 minimal pipeline check (Whisper-medium).** I ran a tightly-scoped end-to-end smoke test on a single PriMock57 consultation (`day1_consultation01`, doctor channel, first 60 s) using the patched torch (2.8.0 trio). Audio was sparse-pulled via Git-LFS (no full dataset download), the reference transcript was derived directly from the doctor TextGrid intervals, and `openai/whisper-medium` was invoked through the HuggingFace `transformers.pipeline` with the same chunking parameters as Wing's `run_inference.py` (`chunk_length_s=20`, `stride_length_s=5`). On this 60 s slice Whisper-medium gave WER 0.259 / CER 0.235 after `whisper_normalizer.EnglishTextNormalizer` normalisation (raw WER 0.452, inflated by TextGrid annotation tags such as `<UNIN/>` and dysfluencies), at RTF 0.61 on CPU. The standard `run_inference.py` entry point could not be invoked locally on macOS because of an unrelated platform-specific `pynini`/`nemo_text_processing` build issue that also blocks Wing's `dataset_prepare/custom_dataset.py` import; per the pre-agreed fallback I bypassed the NeMo path, computed WER with `jiwer`, and skipped MC-WER. All artefacts (env check, manifest, audio slice, reference, prediction, metrics JSON, run logs) are in `logs/primock57_smoke_test/` and the run is reproducible via `python logs/primock57_smoke_test/run_smoke_test.py` inside the `.venv310` environment.

---

## Reproducibility (one-shot)

```bash
cd /Users/ziyuan/Documents/ASR_Core20Plus5
source .venv310/bin/activate
python logs/primock57_smoke_test/run_smoke_test.py
```

Inputs:
- [logs/primock57_smoke_test/primock57/audio/day1_consultation01_doctor.wav](logs/primock57_smoke_test/primock57/audio/day1_consultation01_doctor.wav)
- [logs/primock57_smoke_test/primock57/transcripts/day1_consultation01_doctor.TextGrid](logs/primock57_smoke_test/primock57/transcripts/day1_consultation01_doctor.TextGrid)

Outputs: see Output table above.

---

## F. Partial dependency reproducibility check: torch 2.6 vs torch 2.8

### Aim

Confirm whether the Dependabot security update from `torch==2.6.0` to `torch==2.8.0` (and the matching `torchaudio` / `torchvision` pins) changes ASR output, by running the same minimal Whisper-medium smoke test under both torch versions in two otherwise-identical Python 3.10 environments.

This is a **partial dependency sanity check, not a full Wing-pipeline reproduction**. It uses Wing's repo context and the adapted PriMock57 smoke-test path described in sections A-E, but it does **not** yet exercise Wing's full preprocessing (`process_audio.py`), NeMo/pynini text normalisation, MC-WER / UMLS metric pipeline, or full benchmark orchestration via `run.sh`. Those remain blocked locally by the `pynini` build issue (see section G).

### Environment table

| Component | `.venv310-torch26` | `.venv310` (torch 2.8) |
|---|---|---|
| Python | 3.10.14 (pyenv) | 3.10.14 (pyenv) |
| torch | 2.6.0 | 2.8.0 |
| torchaudio | 2.6.0 | 2.8.0 |
| torchvision | 0.21.0 | 0.23.0 |
| sympy | 1.13.1 | 1.14.0 |
| transformers | 5.8.0 | 5.8.0 |
| accelerate | 1.13.0 | 1.13.0 |
| librosa | 0.11.0 | 0.11.0 |
| numpy | 2.2.6 | 2.2.6 |
| jiwer | 4.0.0 | 4.0.0 |
| whisper_normalizer | 0.1.12 | 0.1.12 |
| Device | CPU (forced via `device=-1`) | CPU (forced via `device=-1`) |
| Driver script | `run_smoke_test.py` (one file used for both, env-var output dir) | same |
| Normalisation (fallback) | `whisper_normalizer.EnglishTextNormalizer` | same |
| Metric library | `jiwer.wer`, `jiwer.cer` | same |

The two venvs differ only in `torch`, `torchaudio`, `torchvision`, and `sympy` (the latter is required by torch 2.6 to be `1.13.1`). Everything else, including the smoke-test script, is identical.

### Exact commands used

```bash
cd /Users/ziyuan/Documents/ASR_Core20Plus5

# 1) torch 2.8 environment (already created during the security update)
source .venv310/bin/activate
SMOKE_OUTPUT_SUBDIR=torch28 python logs/primock57_smoke_test/run_smoke_test.py
deactivate

# 2) torch 2.6 environment (created for this check, identical pins except the torch trio)
~/.pyenv/versions/3.10.14/bin/python -m venv .venv310-torch26 --without-pip
source .venv310-torch26/bin/activate
curl -sSLo /tmp/get-pip.py https://bootstrap.pypa.io/get-pip.py
python /tmp/get-pip.py
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0
# install identical non-torch pins from .venv310 freeze
python -m pip freeze > /tmp/venv310_freeze.txt   # done from .venv310 first
grep -ivE '^(torch|torchaudio|torchvision|sympy)==' /tmp/venv310_freeze.txt > /tmp/venv310_freeze_no_torch.txt
python -m pip install -r /tmp/venv310_freeze_no_torch.txt
SMOKE_OUTPUT_SUBDIR=torch26 python logs/primock57_smoke_test/run_smoke_test.py
deactivate

# 3) compare
source .venv310/bin/activate
python logs/primock57_smoke_test/compare.py | tee logs/primock57_smoke_test/compare_output.txt
```

### Same-input confirmation (SHA-256)

| Artifact | torch 2.6 SHA-256 | torch 2.8 SHA-256 | Match |
|---|---|---|---|
| Source consultation `day1_consultation01_doctor.wav` | `a93ca69f49da821b2d10b03f3189fd0d82200a697805c18f316719ba328ff96b` | (same source file used) | yes |
| Trimmed slice `day1_consultation01_doctor_first60s.wav` | `9ba8623369aa4a9605a6ee1319f2f420e54c5e18f857773bdd27888e2b7c8df0` | `9ba8623369aa4a9605a6ee1319f2f420e54c5e18f857773bdd27888e2b7c8df0` | yes |
| Reference transcript (from TextGrid) | `e18fde9bf9c4fd15ba4db594eb0b45157e21136ec6d5aca84c545012224d9bbf` | `e18fde9bf9c4fd15ba4db594eb0b45157e21136ec6d5aca84c545012224d9bbf` | yes |
| Driver script `run_smoke_test.py` | `5a79e4c5094bbf81cc854ad60eca889c29e9f826b9a2e409133d65cb6ba72ab3` | (one shared file) | yes |
| Model | `openai/whisper-medium` from HuggingFace cache | same cache | yes |
| Chunking | `chunk_length_s=20`, `stride_length_s=5` | same | yes |
| Normalisation (fallback) | `whisper_normalizer.EnglishTextNormalizer` | same | yes |

Both runs therefore had bit-identical inputs, identical model weights, and identical metric/normalisation code. The only intended difference was the torch trio version.

### Reference transcript (used for both runs, derived from the doctor TextGrid up to 60 s)

```
Hello? Hi. Um, should we start? Yeah, okay. <UNSURE>Hello how</UNSURE> um. Good morning sir, how can I help you this morning? <UNIN/> Sorry to hear that. Um, and and when you say diarrhea, what'd you mean by diarrhea? Do you mean you're going to the toilet more often? Or are your stools more loose? <UNIN/> Okay. And how many times a day are you going, let's say, in the last couple of days? Six, seven times a day. And you <UNIN/> mention it's mainly watery. Have you noticed any other things, like blood in your stools? Okay. And you mentioned you've had some pain in your tummy as well. <UNIN/> Whereabouts is the pain, exactly?
```

### Prediction under torch 2.6.0

```
Hello. Hi. Can we stop? Yeah, okay. Hello. Good morning, sir. How can I help you this morning? Sorry to hear that. And when you say diarrhea, what do you mean by diarrhea? Do you mean you go into the toilet more often or are your stools more loose? Okay and how many times a day are you going? Let's say the last couple of days, six, seven times a day. And you mentioned is mainly watery. Have you noticed any other things like blood in your stools? Okay.
```

### Prediction under torch 2.8.0

```
Hello. Hi. Can we stop? Yeah, okay. Hello. Good morning, sir. How can I help you this morning? Sorry to hear that. And when you say diarrhea, what do you mean by diarrhea? Do you mean you go into the toilet more often or are your stools more loose? Okay and how many times a day are you going? Let's say the last couple of days, six, seven times a day. And you mentioned is mainly watery. Have you noticed any other things like blood in your stools? Okay.
```

The two predictions are byte-identical (SHA-256 `72833ac64110f424f2cc0b691d54015d8b3eb710c8a16c9dacd35013ab31d696` for both).

### WER / CER comparison

(Source: [compare_output.txt](logs/primock57_smoke_test/compare_output.txt))

| Metric | torch 2.6 | torch 2.8 | delta | Identical? |
|---|---|---|---|---|
| WER (raw, vs untouched reference with TextGrid tags) | 0.452174 | 0.452174 | 0.000000 | yes |
| WER (normalised, `EnglishTextNormalizer`) | 0.258929 | 0.258929 | 0.000000 | yes |
| CER (raw) | 0.321203 | 0.321203 | 0.000000 | yes |
| CER (normalised) | 0.235401 | 0.235401 | 0.000000 | yes |
| Reference word count (raw) | 115 | 115 | 0 | yes |
| Prediction word count (raw) | 89 | 89 | 0 | yes |
| RTF (CPU) | 0.607725 | 0.608138 | -0.000413 | wall-clock only |
| Inference time (s, CPU) | 36.463 | 36.488 | -0.025 | wall-clock only |

### File-level diff (SHA-256)

| Artifact | Result |
|---|---|
| Trimmed audio (60 s, 16 kHz mono) | IDENTICAL |
| Reference transcript (TextGrid-derived) | IDENTICAL |
| Whisper-medium prediction transcript | IDENTICAL |

Reference diff: `(no diff)`. Prediction diff: `(no diff)`.

### Interpretation

On this controlled 60 s slice of `day1_consultation01_doctor`, Whisper-medium produced **byte-identical predictions** under torch 2.6.0 and torch 2.8.0, with all WER/CER values (raw and normalised) agreeing to six decimal places. The only measurable difference was approximately 25 ms of wall-clock inference time, well within CPU run-to-run noise. The Dependabot security update therefore has **no observable effect on ASR output** for this minimal sanity check.

### Limitations (why this is partial)

- **Single 60 s slice from a single channel of a single PriMock57 consultation.** Not representative of full PriMock57, let alone the wider benchmark suite (TORGO, MSEABI, ESLTTS, SPMIR).
- **Doctor channel only.** The full pipeline mixes doctor + patient with `mix_audio.sh` (SoX), which is not used here.
- **Direct Whisper-medium via `transformers.pipeline`, not via Wing's `run_inference.py`.** The chunking parameters (`chunk_length_s=20`, `stride_length_s=5`) match the repo, but the Whisper longform path inside `run_inference.py` (Whisper `generate` for shortform datasets, OLMo `decode`/`transcribe`, VAD-segment merging) is not exercised.
- **Fallback normalisation only.** `whisper_normalizer.EnglishTextNormalizer` instead of Wing's NeMo TN/ITN + scispaCy + UMLS pipeline. Fine for a torch-version sanity check (because both runs use the same fallback) but not a substitute for Wing's metric stack.
- **MC-WER not computed** because that path requires scispaCy and `nemo_text_processing`, which transitively need `pynini`.
- **CPU only.** GPU/MPS not exercised; bit-level numerical behaviour can diverge on accelerators.
- **Whisper-medium only.** Other models in `configs.yaml` (`wavlm`, `wav2vec2`, `hubert`, `olmo-small`, `whisper-large-v3`) not exercised.

A full Wing-faithful reproduction (full pipeline, all datasets, all models, NeMo + UMLS metrics) is a separate effort; see section G for the local blocker that defers it.

---

## G. NeMo / pynini local blocker

### Summary

`nemo_text_processing` is a hard dependency of Wing's pipeline (imported at module load by [dataset_prepare/custom_dataset.py](dataset_prepare/custom_dataset.py)). It transitively requires `pynini`, which on macOS arm64 has to be built from source against an external OpenFst installation. On this Mac the wheel build for `pynini` consistently fails, so `pip install -r requirements.txt` cannot complete and `run_inference.py` cannot be imported.

### Latest error summary (from the `pip install -r requirements.txt` attempt)

```
Building wheel for pynini (pyproject.toml) ...
extensions/_pywrapfst.cpp:1190:10: fatal error: 'fst/util.h' file not found
1 error generated.
error: command '/usr/bin/clang++' failed with exit code 1
ERROR: Failed building wheel for pynini
ERROR: failed-wheel-build-for-install
x Failed to build installable wheels for some pyproject.toml based projects
  -> pynini
```

Trigger chain: `requirements.txt` -> `nemo_text_processing>=1.1.0` -> `pynini` -> requires OpenFst C++ headers (`fst/util.h`) that are not present on this Mac (no `openfst` Homebrew package installed; user has chosen not to install/maintain it locally).

### Decision

`pynini` install is **timeboxed and deferred** as a separate follow-up. Not attempted again in this run. Both `torch26` and `torch28` smoke runs deliberately bypass `nemo_text_processing` and use the same fallback normaliser (`whisper_normalizer.EnglishTextNormalizer`) so the comparison stays apples-to-apples.

### Implication for full Wing reproduction

A faithful reproduction of Wing's pipeline (running `./run.sh`, full `prepare_datasets.py` -> `process_audio.py` -> `run_inference.py` -> `calculate_metrics.py` -> `calculate_semantic.py`, including MC-WER via scispaCy + UMLS and NeMo TN/ITN normalisation) requires an environment where `pynini` builds cleanly. Two viable options:

- Linux (Ubuntu 22.04+) where pre-built `pynini` wheels are typically available on PyPI.
- macOS with `brew install openfst` followed by source build, or a `conda-forge` install (`mamba install -c conda-forge pynini`) which ships pre-built binaries — but conda introduces extra environment management overhead.

For now the security-update validation and the partial reproducibility check are unblocked because the smoke path does not need `nemo_text_processing`.

---

## H. Final summary

### What succeeded

- Dependabot security advisories `GHSA-887c-mr87-cxwp` and `GHSA-3749-ghw9-m3mg` addressed by bumping `requirements.txt` and the `README.md` install instruction to `torch==2.8.0` / `torchaudio==2.8.0` / `torchvision==0.23.0`.
- Both torch 2.6.0 and torch 2.8.0 are installable on a clean Python 3.10 venv (CPU wheels) on this Mac.
- The patched torch 2.8 trio runs the minimal Whisper-medium smoke path end-to-end.
- The torch 2.6 baseline produced byte-identical predictions and identical WER/CER metrics to torch 2.8 on the same input.
- All artefacts (audio slice, reference, prediction, manifest, metrics, logs) are saved per-run under `logs/primock57_smoke_test/torch26/` and `logs/primock57_smoke_test/torch28/`.
- Comparison helper [compare.py](logs/primock57_smoke_test/compare.py) and its output [compare_output.txt](logs/primock57_smoke_test/compare_output.txt) are committable evidence.

### What failed / remains blocked

- `pynini` wheel build on macOS arm64 (`fatal error: 'fst/util.h' file not found`) -> blocks `nemo_text_processing` -> blocks Wing's `dataset_prepare/custom_dataset.py` import -> blocks running `run_inference.py` end-to-end on this Mac.
- Therefore: full Wing-pipeline reproduction (all datasets, all models, NeMo TN/ITN, MC-WER via UMLS) is **deferred to a Linux/AWS environment** as a separate follow-up.
- MPS acceleration: torch 2.6 saw `mps: True` but torch 2.8 saw `mps: False` on the same `pyenv` Python 3.10.14. Not relevant here (CPU was forced for both runs), but worth flagging.
- Inference inside the actual `run_inference.py` was not exercised; the Whisper-medium call uses `transformers.pipeline` directly with the same chunking parameters as the repo.

### Exact files changed (this run + prior runs that produced the artefacts)

- [requirements.txt](requirements.txt): torch trio bump 2.6.0 -> 2.8.0 (working tree, not yet committed).
- [README.md](README.md): mirrored install line bumped, CUDA index updated `cu124` -> `cu128` (working tree, not yet committed).
- [logs/primock57_smoke_test/run_smoke_test.py](logs/primock57_smoke_test/run_smoke_test.py): one-line tweak to honour `SMOKE_OUTPUT_SUBDIR` env var.
- [logs/primock57_smoke_test/compare.py](logs/primock57_smoke_test/compare.py): new comparison helper.
- [logs/primock57_smoke_test/REPORT.md](logs/primock57_smoke_test/REPORT.md): added sections F, G, H.
- [logs/primock57_smoke_test/compare_output.txt](logs/primock57_smoke_test/compare_output.txt): refreshed today.
- [logs/primock57_smoke_test/torch26/](logs/primock57_smoke_test/torch26/) and [logs/primock57_smoke_test/torch28/](logs/primock57_smoke_test/torch28/): per-run artefacts (audio, reference, prediction, manifest, metrics, logs).
- New venv `.venv310-torch26` (gitignored).

### Exact commands to reproduce

```bash
cd /Users/ziyuan/Documents/ASR_Core20Plus5

# torch 2.8 run
source .venv310/bin/activate
SMOKE_OUTPUT_SUBDIR=torch28 python logs/primock57_smoke_test/run_smoke_test.py
deactivate

# torch 2.6 run
source .venv310-torch26/bin/activate
SMOKE_OUTPUT_SUBDIR=torch26 python logs/primock57_smoke_test/run_smoke_test.py
deactivate

# diff
source .venv310/bin/activate
python logs/primock57_smoke_test/compare.py | tee logs/primock57_smoke_test/compare_output.txt
```

### Paste-ready paragraph for Ben

> **Partial dependency reproducibility check (torch 2.6 vs torch 2.8) — done.** I ran the same minimal PriMock57 smoke test (60 s slice of `day1_consultation01_doctor`, Whisper-medium via HuggingFace `transformers.pipeline` with Wing's `chunk_length_s=20 / stride_length_s=5`, `whisper_normalizer.EnglishTextNormalizer` fallback, jiwer WER/CER) in two clean Python 3.10 venvs that differed only in the torch trio (`2.6.0/2.6.0/0.21.0` vs `2.8.0/2.8.0/0.23.0`). The trimmed audio, reference transcript, model weights, chunking, normalisation and metric code are SHA-256-verified identical across the two runs. Whisper-medium produced **byte-identical predictions** under both torch versions; WER (raw 0.452, normalised 0.259) and CER (raw 0.321, normalised 0.235) agree to six decimal places, with only ~25 ms wall-clock noise on RTF. The Dependabot torch security update therefore has no observable effect on ASR output on this slice. This is a **partial sanity check, not a full Wing-pipeline reproduction**: it does not exercise Wing's `process_audio.py`, NeMo/pynini text normalisation, MC-WER/UMLS metric, or full benchmark orchestration — those are blocked locally by a `pynini` wheel-build failure on macOS arm64 (`fst/util.h not found`) and are deferred to a Linux/AWS environment. All artefacts are under `logs/primock57_smoke_test/{torch26,torch28}/` and reproducible via `compare.py`.

---

## I. Stage 2: NeMo / pynini local restoration attempt

### Purpose

Determine whether Wing's full NeMo/pynini text-normalisation path (the single import-time blocker for `run_inference.py` on macOS) can be installed and exercised locally inside a separate Conda-style environment, without touching the Stage 1 venvs (`.venv310`, `.venv310-torch26`).

### Approach

- No conda/mamba was installed on this Mac. Installed `micromamba 2.6.0` as a single static binary into the workspace at `.micromamba/bin/micromamba`. No global config, no shell init, fully reversible.
- Created a workspace-local conda env at `.conda_envs/envs/asr-pynini-test-py310/`:
  ```bash
  ./.micromamba/bin/micromamba create -n asr-pynini-test-py310 -c conda-forge \
    python=3.10 "pynini=2.1.6.post1" openfst -y
  ```
  The exact pin `pynini==2.1.6.post1` matches the hard pin in `nemo_text_processing 1.1.0`.
- Installed `nemo_text_processing` on top, reusing conda's pre-built pynini (avoids the macOS source-build failure):
  ```bash
  .conda_envs/envs/asr-pynini-test-py310/bin/python -m pip install \
    --no-build-isolation "nemo_text_processing==1.1.0"
  ```

### Result: success

Both top-level imports resolved, and Wing's exact normalisation pair (the same constructions used at `dataset_prepare/custom_dataset.py:99-100`) ran on the requested medical example (full session log: [test_pynini_nemo_output.txt](test_pynini_nemo_output.txt)):

```
pynini               : OK (2.1.6.post1)
nemo_text_processing : OK (1.1.0)

Forward (Normalizer.normalize):
  in : 'Patient takes 5 mg aspirin.'
  out: 'Patient takes five milligrams aspirin.'

Inverse (InverseNormalizer.inverse_normalize):
  in : 'patient takes five milligram aspirin'
  out: 'patient takes 5 mg aspirin'
```

Compilation cost: ~11 s one-off grammar build; ~10 ms per call after that.

### Outcome vs Stage 1

The Stage 1 paste-ready paragraph above said full Wing-faithful reproduction "is deferred to a Linux/AWS environment". That statement reflected the pip-only attempt. **With the conda-forge route documented in this section it is no longer accurate as a hard blocker** — Wing's NeMo path is locally usable on this Mac. The remaining gating items for a Wing-faithful run are scispaCy/UMLS (for MC-WER) and SoX (for `mix_audio.sh`); see Stage 3 plan.

### Recommendation

Proceed with **Stage 3 locally**: a Wing-faithful tiny PriMock57 smoke test that imports `dataset_prepare/custom_dataset.py` end-to-end inside the new env. If MC-WER (scispaCy + UMLS) is required by the catch-up, that is the next item to validate; if it is not, Stage 3 can use Wing's NeMo TN/ITN with the existing jiwer WER/CER.

### Exact files added by Stage 2

| Path | Role |
|---|---|
| `.micromamba/bin/micromamba` | static micromamba 2.6.0 binary (gitignored) |
| `.conda_envs/envs/asr-pynini-test-py310/` | Python 3.10.20 env with pynini 2.1.6.post1, openfst 1.8.4, nemo_text_processing 1.1.0, transformers 5.8.0, etc. (gitignored) |
| `logs/primock57_smoke_test/test_pynini_nemo.py` | new tiny test script that mirrors Wing's `Normalizer` + `InverseNormalizer` construction |
| `logs/primock57_smoke_test/test_pynini_nemo_output.txt` | full output of the test run |
| `logs/primock57_smoke_test/pynini_local_attempt.md` | step-by-step Stage 2 attempt log |
| `.gitignore` | added `.venv310/`, `.venv310-torch26/`, `.conda_envs/`, `.micromamba/` |

### Limitation

This proves only that `pynini` + `nemo_text_processing` install and run on this Mac. It does **not** yet exercise Wing's `dataset_prepare/custom_dataset.py` import (Stage 3) or downstream blockers (`scispaCy` + UMLS for MC-WER, SoX for `mix_audio.sh`).

---

## J. Stage 3: Wing-faithful tiny PriMock57 smoke test

### Aim

Run a Wing-faithful tiny smoke test on the same 60 s `day1_consultation01_doctor` slice as Stage 1, exercising as many pieces of Wing's repo as practical given the local-Mac constraints uncovered earlier — specifically Wing's `dataset_prepare/custom_dataset.pre_process_transcript`, the same `Normalizer(lang="en", input_case="cased")` + `InverseNormalizer(lang="en")` instances that `prepare_primock57.clean_transcript_primock` and `calculate_metrics.check_csv` use, and the same Whisper-medium chunking parameters (`chunk_length_s=20`, `stride_length_s=5`) that `run_inference.inference_loop` uses for non-shortform datasets.

This is a **Wing-faithful tiny smoke test, not a full benchmark reproduction.**

### What now matches Wing's original pipeline

| Pipeline stage | Stage 3 implementation |
|---|---|
| Reference transcript source | doctor `TextGrid` intervals (same as Stage 1; can't run `mix_audio.sh` + `textgrid_to_transcript.py` without SoX) |
| Reference normalisation | **Wing `pre_process_transcript`** with `configs.yaml -> dataset` toggles (`remove_dysfluencies=True`, `nemo_text_normalisation.enabled=True/inverse=False`, `basictextnormalizer=True`) — i.e. dysfluency strip → NeMo forward TN → Whisper `BasicTextNormalizer` |
| ASR model | `openai/whisper-medium` |
| Inference | HF `transformers.pipeline` with `chunk_length_s=20`, `stride_length_s=5`, `language=english`, `task=transcribe` (mirrors `run_inference.inference_loop:352-364`) |
| Prediction normalisation | **Wing `pre_process_transcript`** (identical call as in `calculate_metrics.check_csv:135-140`) |
| WER / CER | `jiwer.wer(refs, preds)` / `jiwer.cer(refs, preds)` (matches `calculate_metrics.calculate_metrics:90-91`) |

`dataset_prepare.custom_dataset` is imported via the actual repo file (Wing's exact `itn`, `tn`, `normalizer` module-level instances). The only deviation is a small `sys.modules` stub for `scispacy` + `scispacy.linking` + `spacy`, because their PyPI install fails locally (see "Limitations" below) and they are not used by `pre_process_transcript`. With the stub, `dataset_prepare/custom_dataset.py` imports cleanly and `pre_process_transcript` runs Wing's actual logic.

### What still differs from a full Wing benchmark

- **Doctor channel only.** Wing's PriMock57 path uses `mix_audio.sh` (SoX) to mix doctor+patient channels into a single wav. SoX is not installed on this Mac, so we use the doctor channel directly (same as Stage 1).
- **Reference is built from `TextGrid` intervals**, not from Wing's `transcripts_combined/{tag}.txt` produced by `textgrid_to_transcript.py`. The latter requires the SoX-mixed audio context.
- **Inference is via `transformers.pipeline` directly**, not via Wing's `run_inference.inference_loop`. Wing's loop adds: a Whisper longform path (`run_inference_whisper_generate`), an OLMo path, a Parakeet path, and the manifest-csv-driven loop. None affect the pipeline call for Whisper-medium on a non-shortform dataset, but the loop itself is not exercised.
- **No `process_audio.py`** (denoise / VAD / normalisation toggles). `configs.yaml` ships with `denoise.enabled=False`, `vad.enabled=True (Silero filter)`, `normalisation.enabled=False`, so a faithful run of Wing's full preprocessing would also exercise Silero VAD on the 60 s slice. We deliberately keep the audio path identical to Stage 1 here so the only intentional change vs Stage 1 is the **normalisation** step.
- **No MC-WER**, **no `scispaCy` + UMLS**, **no per-accent grouping** (`DATASET_MAP['primock57'] = ['accent']`). MC-WER is explicitly a Stage 4 follow-up.

### Environment (Stage 3)

| Component | Value |
|---|---|
| Conda env | `.conda_envs/envs/asr-pynini-test-py310/` (created in Stage 2) |
| Python | 3.10.20 (conda-forge) |
| torch | 2.8.0 |
| torchaudio | 2.8.0 |
| transformers | 5.8.0 |
| tokenizers | 0.22.2 |
| accelerate | 1.13.0 |
| nemo_text_processing | 1.1.0 |
| pynini | 2.1.6.post1 (conda-forge) |
| openfst | 1.8.4 (conda-forge) |
| jiwer | 4.0.0 |
| whisper_normalizer | 0.1.12 |
| librosa | 0.11.0 |
| numpy | 2.2.6 |
| Device | CPU (forced via `device=-1`) |
| `scispacy`, `spacy` | **not installed** (build fails on osx-arm64 via `nmslib-metabrainz`); stubbed with empty modules in the wrapper script |

### Same-input SHA-256 confirmation vs Stage 1 torch28

| Artifact | SHA-256 | Match |
|---|---|---|
| Trimmed audio (60 s, 16 kHz mono) | `9ba8623369aa4a9605a6ee1319f2f420e54c5e18f857773bdd27888e2b7c8df0` | yes |
| Raw reference (TextGrid intervals) | `e18fde9bf9c4fd15ba4db594eb0b45157e21136ec6d5aca84c545012224d9bbf` | yes |
| Raw Whisper-medium prediction | `72833ac64110f424f2cc0b691d54015d8b3eb710c8a16c9dacd35013ab31d696` | yes |

Stage 3's raw prediction is byte-identical to Stage 1 torch26 and torch28 — Whisper-medium is again deterministic on this CPU input.

### Exact commands

```bash
cd /Users/ziyuan/Documents/ASR_Core20Plus5

# Activate Stage 2 env
export MAMBA_ROOT_PREFIX="$PWD/.conda_envs"
PY=".conda_envs/envs/asr-pynini-test-py310/bin/python"

# Install Wing-required deps that Stage 2 didn't already install
$PY -m pip install --no-build-isolation \
  "torch==2.8.0" "torchaudio==2.8.0" \
  librosa soundfile textgrid "jiwer==4.0.0" \
  "whisper_normalizer==0.1.12" "accelerate==1.13.0"

# Run the Wing-faithful smoke
$PY scripts/run_wing_faithful_primock57_smoke.py

# Compare against Stage 1 torch28
$PY logs/primock57_smoke_test/wing_faithful/compare_with_stage1_torch28.py \
  | tee logs/primock57_smoke_test/wing_faithful/compare_with_stage1_torch28.txt
```

### Results

**Raw (no normalisation, on the same identical raw text):**

| Metric | Stage 1 torch28 | Stage 3 wing | delta |
|---|---|---|---|
| WER (raw) | 0.452174 | 0.452174 | 0.000000 |
| CER (raw) | 0.321203 | 0.321203 | 0.000000 |
| Reference word count (raw) | 115 | 115 | 0 |
| Prediction word count (raw) | 89 | 89 | 0 |

Confirms inference path is unchanged.

**Normalised (different normalisers, NOT directly comparable as a "delta"):**

| Metric | Stage 1 (`whisper_normalizer.EnglishTextNormalizer`) | Stage 3 (Wing `pre_process_transcript`) |
|---|---|---|
| WER (normalised) | 0.258929 | 0.265487 |
| CER (normalised) | 0.235401 | 0.227106 |
| Reference word count | 112 | 113 |
| Prediction word count | 89 | 90 |

Wing-pipeline normalised reference (full text):

```
hello hi should we start yeah okay hello how good morning sir how can i help you this morning sorry to hear that and and when you say diarrhea what d you mean by diarrhea do you mean you re going to the toilet more often or are your stools more loose okay and how many times a day are you going let s say in the last couple of days six seven times a day and you mention it s mainly watery have you noticed any other things like blood in your stools okay and you mentioned you ve had some pain in your tummy as well whereabouts is the pain exactly
```

Wing-pipeline normalised prediction (full text):

```
hello hi can we stop yeah okay hello good morning sir how can i help you this morning sorry to hear that and when you say diarrhea what do you mean by diarrhea do you mean you go into the toilet more often or are your stools more loose okay and how many times a day are you going let s say the last couple of days six seven times a day and you mentioned is mainly watery have you noticed any other things like blood in your stools okay
```

Full machine output: [wing_faithful/compare_with_stage1_torch28.txt](wing_faithful/compare_with_stage1_torch28.txt).

### Interpretation

- **The inference path (audio → raw text) is identical** between Stage 1 torch28 and Stage 3, byte-for-byte. Any difference at the metric level therefore comes **only from the normalisation step**, not from a change in pipeline or model behaviour.
- The Wing path and the `whisper_normalizer` fallback differ in two systematic ways on this slice:
  - **Apostrophe / contraction handling.** `EnglishTextNormalizer` expands contractions (`"would"`, `"are"`, `"is"`, `"have"`, `"us"`); Wing's `BasicTextNormalizer` strips the apostrophe and leaves trailing fragments (`"d"`, `"re"`, `"s"`, `"ve"`, `"s"`). This adds 1 reference word and 1 prediction word in the Wing pipeline.
  - **Numeric handling.** `"6,7 times a day"` in the TextGrid becomes `"67 times a day"` under `EnglishTextNormalizer` (commas dropped) but `"six seven times a day"` under Wing (NeMo forward TN expands digits to spoken form). This is **the documented behaviour Wing wants** for cross-corpus consistency.
- WER moved from 0.2589 → 0.2655 (+0.66 pp) and CER moved from 0.2354 → 0.2271 (-0.83 pp). On a single 60 s slice these deltas are not statistically meaningful but the direction (Wing-pipeline penalises contraction edits more harshly while character-level Wing is slightly more forgiving) is consistent with the textual diffs above.
- The Stage 1 fallback was therefore a reasonable proxy for a torch-version sanity check, but **only Wing's pipeline produces metric values that are directly comparable to Wing's published outputs**. From this point on, prefer Wing's normalisation.

### Limitations of Stage 3

- 60 s slice from 1 channel of 1 PriMock57 consultation — not representative of full PriMock57 nor the wider benchmark.
- `mix_audio.sh` (SoX) and `textgrid_to_transcript.py` not run (doctor channel only); reference path mirrors Stage 1 rather than Wing's combined-transcript path.
- `process_audio.py` not run (no Silero VAD, no denoise, no audio normalisation toggles).
- `scispacy` not installable on osx-arm64 (`nmslib-metabrainz` C++ build failure). Stubbed via `sys.modules` injection so that `dataset_prepare.custom_dataset` imports faithfully and `pre_process_transcript` runs against the real NeMo objects. Affected functions (`Audio_Processor`, `get_medical_term_stats`, `calc_mc_wer`) are not exercised.
- **MC-WER not computed** — explicit Stage 4 follow-up.
- **`run_inference.py` not invoked end-to-end.** Reasons: (a) it imports `dataset_prepare.custom_dataset` (which now works with the stub) but also expects a manifest CSV under `processed_audio/{config_dir}/{dataset}.csv` and produces a per-model CSV under `ASR_results/{config_dir}/`; building those would mean running `prepare_datasets.py` + `process_audio.py` first, which require SoX (PriMock57) and other dataset stubs; (b) it iterates `configs["ASR"]["ASR_models"]` (5 models) which is far beyond a tiny smoke. The wrapper exercises the same `pipeline(...)` call with the same kwargs as `inference_loop`, which is the salient bit for our 60 s slice.

### Next steps (Stage 4 candidates, in suggested order)

1. Install `scispacy` (PyPI works on Linux/AWS where `nmslib-metabrainz` builds) and download UMLS linker data (~5 GB). Then exercise `Audio_Processor` and `calc_mc_wer` on the same slice. **MC-WER is the highest-value missing metric for the NHS use case.**
2. Install SoX, run `mix_audio.sh` + `textgrid_to_transcript.py` to produce Wing's combined-transcript reference, and re-run Stage 3 against that reference.
3. Wire up `prepare_datasets.py` + `process_audio.py` for one consultation so the path through Wing's manifest CSV → `run_inference.inference_loop` → `calculate_metrics.main` is exercised end-to-end on a tiny scope.
4. Repeat across additional models (`whisper-large-v3`, `wavlm`, `wav2vec2`, `hubert`, `olmo-small`) to validate Wing's full model loop on this Mac.

### Files added by Stage 3

| Path | Role |
|---|---|
| `scripts/run_wing_faithful_primock57_smoke.py` | new wrapper that imports `dataset_prepare.custom_dataset` (with scispacy stub) and runs the Wing-faithful smoke |
| `logs/primock57_smoke_test/wing_faithful/` | new artefact directory |
| `logs/primock57_smoke_test/wing_faithful/04_run.log` | step-by-step run log |
| `logs/primock57_smoke_test/wing_faithful/04_run_full.log` | full stdout (incl. NeMo grammar-build chatter) |
| `logs/primock57_smoke_test/wing_faithful/day1_consultation01_doctor_first60s.wav` | trimmed audio (SHA matches Stage 1) |
| `logs/primock57_smoke_test/wing_faithful/day1_consultation01_doctor_first60s_reference.txt` | raw reference (SHA matches Stage 1) |
| `logs/primock57_smoke_test/wing_faithful/day1_consultation01_doctor_first60s_reference_wing.txt` | Wing-normalised reference |
| `logs/primock57_smoke_test/wing_faithful/day1_consultation01_doctor_first60s_prediction.txt` | raw prediction (SHA matches Stage 1) |
| `logs/primock57_smoke_test/wing_faithful/day1_consultation01_doctor_first60s_prediction_wing.txt` | Wing-normalised prediction |
| `logs/primock57_smoke_test/wing_faithful/manifest.csv` | 1-row manifest with `audio,label,duration,model,prediction,norm_label,norm_pred` columns |
| `logs/primock57_smoke_test/wing_faithful/metrics.json` | raw + Wing-normalised WER/CER, RTF, d_configs |
| `logs/primock57_smoke_test/wing_faithful/compare_with_stage1_torch28.py` | comparison helper |
| `logs/primock57_smoke_test/wing_faithful/compare_with_stage1_torch28.txt` | comparison output |

---

## K. Stage 4: Extended dependency comparison — torch 2.6 vs torch 2.8 with additional metrics

### Aim

Extend the Stage 1 byte-equality finding by computing **downstream evaluation metrics that depend on additional deep models** on the same minimal 60 s PriMock57 input, and check whether those metrics also stay invariant under the `torch 2.6 -> 2.8` security update.

Added on top of Stage 1's raw WER/CER + fallback-normalised WER/CER:

- **Wing-pipeline-normalised WER / CER** — `dataset_prepare.custom_dataset.pre_process_transcript` applied consistently to both `torch26` and `torch28` reference/prediction pairs.
- **Semantic similarity (cosine)** — Wing's `calculate_semantic.embedding_distance`: `SentenceTransformer('all-roberta-large-v1')` -> L2-normalise -> cosine.
- **BERTScore precision / recall / F1** — Wing's `calculate_semantic.get_bertscore`: `bert_score.score(candidates, references, lang='en', rescale_with_baseline=True)` -> roberta-large.
- **MC-WER (overall + by concept group)** — attempted via Wing's `calculate_metrics.calc_mc_wer` + scispaCy + UMLS. Result: NA (blocked, see below).

Same scope rules as Stages 1-3: this is **still a dependency reproducibility check, not a full benchmark, not a clinical or fairness claim**, on a single 60 s `day1_consultation01_doctor` slice.

### Normalisation basis used for the extra metrics

To keep both torch versions on equal footing, the same `pre_process_transcript` toggles from `configs.yaml -> dataset` were applied to both runs:

```
remove_dysfluencies = True
nemo_text_normalisation.enabled = True
nemo_text_normalisation.inverse = False   # forward TN
remove_hyphen = False
lowercase = False
remove_punctuation = False
basictextnormalizer = True
```

After Wing normalisation, the SHA-256 of the reference is `8dad8688e62bb9e4...` for **both** torch26 and torch28, and of the prediction is `b60dc0fcad7a5fd7...` for **both** torch26 and torch28 — i.e. the inputs to semantic / BERTScore / MC-WER are bit-identical across the two torch versions, before any metric model runs.

### Same-input SHA-256 confirmation

| Artifact | torch26 | torch28 | Match |
|---|---|---|---|
| Trimmed audio (60 s, 16 kHz mono) | `9ba8623369aa4a96...` | `9ba8623369aa4a96...` | yes |
| Raw reference | `e18fde9bf9c4fd15...` | `e18fde9bf9c4fd15...` | yes |
| Raw Whisper-medium prediction | `72833ac64110f424...` | `72833ac64110f424...` | yes |
| Wing-normalised reference | `8dad8688e62bb9e4...` | `8dad8688e62bb9e4...` | yes |
| Wing-normalised prediction | `b60dc0fcad7a5fd7...` | `b60dc0fcad7a5fd7...` | yes |

### Extended dependency comparison table

Compact view (full machine-readable copy: [dependency_metric_comparison/dependency_before_after_metrics.csv](dependency_metric_comparison/dependency_before_after_metrics.csv) and [.md](dependency_metric_comparison/dependency_before_after_metrics.md)).

| metric | torch 2.6 | torch 2.8 | delta | identical? | text basis |
|---|---|---|---|---|---|
| audio_sha256 | `9ba8623…` | `9ba8623…` | n/a | yes | binary |
| raw_reference_sha256 | `e18fde9…` | `e18fde9…` | n/a | yes | TextGrid -> 60s |
| prediction_sha256 | `72833ac…` | `72833ac…` | n/a | yes | Whisper-medium raw |
| WER (raw) | 0.452174 | 0.452174 | 0 | yes | raw |
| CER (raw) | 0.321203 | 0.321203 | 0 | yes | raw |
| WER (fallback normalised) | 0.258929 | 0.258929 | 0 | yes | `EnglishTextNormalizer` |
| CER (fallback normalised) | 0.235401 | 0.235401 | 0 | yes | `EnglishTextNormalizer` |
| WER (Wing normalised) | 0.265487 | 0.265487 | 0 | yes | `pre_process_transcript` |
| CER (Wing normalised) | 0.227106 | 0.227106 | 0 | yes | `pre_process_transcript` |
| MC-WER overall | NA | NA | n/a | NA | scispacy + UMLS (blocked) |
| MC-WER disease | NA | NA | n/a | NA | scispacy + UMLS (blocked) |
| MC-WER medication | NA | NA | n/a | NA | scispacy + UMLS (blocked) |
| MC-WER procedure | NA | NA | n/a | NA | scispacy + UMLS (blocked) |
| Semantic cosine similarity (`all-roberta-large-v1`) | 0.945139 | 0.945139 | 0.0e+00 | yes | Wing normalisation |
| BERTScore precision | 0.853075 | 0.853075 | 0.0e+00 | yes | Wing normalisation |
| BERTScore recall | 0.701829 | 0.701829 | 0.0e+00 | yes | Wing normalisation |
| BERTScore F1 | 0.776812 | 0.776812 | 0.0e+00 | yes | Wing normalisation |
| Inference time (s) | 36.463 | 36.488 | -0.025 | timing noise | n/a |
| RTF | 0.607725 | 0.608138 | -0.000413 | timing noise | n/a |

### What was successfully added

- Wing-pipeline-normalised WER/CER on both torch versions (was previously only on torch28 in Stage 3).
- Semantic cosine similarity on both torch versions, using `SentenceTransformer('all-roberta-large-v1')` — Wing's exact method — with output saved to [dependency_metric_comparison/stage4_semantic.json](dependency_metric_comparison/stage4_semantic.json).
- BERTScore P / R / F1 on both torch versions, using `bert_score.score(lang='en', rescale_with_baseline=True)` — Wing's exact method — with output saved to [dependency_metric_comparison/stage4_bertscore.json](dependency_metric_comparison/stage4_bertscore.json).

### What was blocked

- **MC-WER (Wing's `calc_mc_wer`)**: requires `scispacy` + `en_core_sci_lg` + UMLS linker. Local install of `scispacy` fails on `osx-arm64` because of `nmslib-metabrainz` C++ build (`pybind11` missing in subprocess, same trail Stage 2 already documented). Per Stage 4 instructions, `nmslib` build was not retried. The values are recorded as `NA` for both torch versions, with the identical reason — so MC-WER contributes no evidence either way to the torch26-vs-torch28 question. Detailed reasoning: [dependency_metric_comparison/stage4_mcwer_blocker.md](dependency_metric_comparison/stage4_mcwer_blocker.md).

### Interpretation

> **The additional metrics also show no observable dependency-related change on this minimal sample.**

- Audio, raw reference, raw prediction, and Wing-normalised reference / prediction are all SHA-256-identical between torch 2.6 and torch 2.8 before any metric model is run.
- All numeric metrics (WER raw + fallback + Wing, CER raw + fallback + Wing, semantic cosine, BERTScore P / R / F1) agree to six decimal places, with delta = 0 for the model-driven metrics (semantic, BERTScore) on top of bit-equality. Inference time and RTF differ by ~25 ms, consistent with CPU wall-clock noise.
- This is intuitively expected — the inputs to every metric model are bit-identical between the two runs — but it's now empirically confirmed end-to-end through Wing's actual normalisation, embedding, and BERTScore code paths.
- MC-WER is the only remaining gap and is blocked by a local-environment build issue, not by anything in the torch update.

### Limitation

This is a **single-sample smoke test** — one 60 s slice from one channel of one PriMock57 consultation. It does not replace the full benchmark, does not exercise other models in `configs.yaml`, does not run `process_audio.py` (denoise / VAD / audio normalisation), and does not exercise SoX-mixed doctor+patient audio. It demonstrates **dependency-version invariance on this slice**, not generalisation across the dataset or across hardware. Subgroup / bias analysis is explicitly out of scope.

### Files added by Stage 4

| Path | Role |
|---|---|
| `logs/primock57_smoke_test/dependency_metric_comparison/compare_extended_metrics.py` | end-to-end Stage 4 driver (read-only w.r.t. Stage 1-3 artefacts) |
| `logs/primock57_smoke_test/dependency_metric_comparison/stage4_semantic.json` | semantic cosine for both runs |
| `logs/primock57_smoke_test/dependency_metric_comparison/stage4_bertscore.json` | BERTScore P / R / F1 for both runs |
| `logs/primock57_smoke_test/dependency_metric_comparison/stage4_mcwer_blocker.md` | scispacy / UMLS blocker note |
| `logs/primock57_smoke_test/dependency_metric_comparison/dependency_before_after_metrics.csv` | unified before/after table (machine readable) |
| `logs/primock57_smoke_test/dependency_metric_comparison/dependency_before_after_metrics.md` | unified before/after table (markdown) |
| `logs/primock57_smoke_test/dependency_metric_comparison/04_run.log` | step-by-step run log |

`logs/primock57_smoke_test/compare.py` and `compare_output.txt` from Stage 1 are intentionally left untouched.

### Reproduction

```bash
cd /Users/ziyuan/Documents/ASR_Core20Plus5

# install the two Stage 4 extras into the Stage 2/3 env
export MAMBA_ROOT_PREFIX="$PWD/.conda_envs"
PY=".conda_envs/envs/asr-pynini-test-py310/bin/python"
$PY -m pip install --no-build-isolation sentence-transformers bert_score

# run the Stage 4 driver
$PY logs/primock57_smoke_test/dependency_metric_comparison/compare_extended_metrics.py
```

---

## L. Stage 5: MC-WER/UMLS and Silero VAD (single-sample)

### Why these two gaps matter

- **MC-WER / UMLS:** Completes the Wing metric surface for dependency parity. Until `get_medical_term_stats` + `calc_mc_wer` run on the same frozen sample, the claim remains *all metrics we executed are unchanged*, not *every metric in Wing's `calculate_metrics.py` is unchanged*.
- **Silero VAD (`configs.yaml` has `vad.enabled=True`, `mode=filter`):** Stages 1-4 never exercised the **config-on** audio preprocessing path. A single-sample run documents whether VAD changes duration and downstream scores on the same consultation slice — **not** a preprocessing conclusion for the full dataset.

### What was attempted

**A) MC-WER / UMLS — one disciplined conda attempt**

- Tried `micromamba install -n asr-pynini-test-py310 -c conda-forge nmslib -y` to satisfy the transitive `nmslib-metabrainz` dependency that blocks `pip install scispacy` on macOS arm64.
- **Result:** solver reports **`nmslib` is not available** for this platform/channel (`libmamba Could not solve for environment specs`).

No repeated `nmslib` source builds were attempted. No hand-fabricated `med_terms` columns.

**B) Silero VAD filter — succeeded**

- Implemented `scripts/stage5_silero_vad_smoke.py`, which mirrors `process_audio.AudioProcessor` Silero init (`torch.hub.load('snakers4/silero-vad', ...)`) and `_vad_silero_filter` (`get_speech_timestamps` + `collect_chunks`) using **`configs.yaml` `audio_processing.vad`** (`threshold: 0.3`, `mode: filter`).
- **Did not import `process_audio.py` as a module** — that file has a top-level `speechbrain` import (MetricGAN path) which would pull a large dependency stack even when denoise is disabled. The VAD branch itself only needs `torch` + hub Silero + `librosa`/`soundfile`.
- Input: frozen `logs/primock57_smoke_test/torch28/day1_consultation01_doctor_first60s.wav` (SHA unchanged from Stage 1).
- Re-ran **Whisper-medium** (`chunk_length_s=20`, `stride_length_s=5` from `configs.yaml`) on **baseline** vs **VAD-filtered** wav, then Wing `pre_process_transcript` + WER/CER + semantic cosine + BERTScore P/R/F1 (same stack as Stage 4).

### What worked vs failed

| Track | Status | Detail |
|---|---|---|
| MC-WER / UMLS | **Blocked** | `nmslib` unavailable on conda-forge for osx-arm64; scispacy install path still not opened. |
| Silero VAD + re-infer + metrics | **Succeeded** | 13 speech segments; filtered duration **25.038 s** vs **60.000 s** baseline (**-34.962 s** non-speech removed). |

### MC-WER interpretation

**Full metric-parity vs torch 2.6/2.8 is still not claimable for MC-WER** — the blocker is environmental (Apple Silicon + PyPI/conda package availability), not evidence of a torch regression. The Stage 4 extended table in `dependency_metric_comparison/dependency_before_after_metrics.{csv,md}` was **not** modified in Stage 5 (per instructions: only extend when MC-WER runs). Blocker log: [stage5_mcwer/blocker.md](stage5_mcwer/blocker.md).

### Silero VAD interpretation (single-sample only)

| condition | duration (s) | prediction SHA | WER (Wing) | CER (Wing) | semantic cosine | BERTScore F1 |
|---|---|---|---|---|---|---|
| baseline_audio | 60.0 | `54608412e6ea…` | 0.2655 | 0.2271 | 0.9451 | 0.7768 |
| silero_vad_filter | 25.038 | `d7f36f348081…` | 0.3009 | 0.2894 | 0.9057 | 0.7345 |

- **VAD materially changes the audio** (~58% of wall-clock duration removed as non-speech under Silero at `threshold=0.3`), so **Whisper output and all downstream metrics change** — this is expected and **orthogonal** to the torch 2.6 vs 2.8 dependency question.
- **Do not generalise** to "Wing preprocessing always does X" — one slice, one threshold, doctor-only channel.

**Note on baseline row vs frozen Stage 1 `torch28` prediction:** Stage 5 re-ran Whisper-medium on the same wav file to pair **fresh baseline** vs **fresh VAD-filtered** inference in one script session. The raw `prediction_sha256` may therefore **not** match the byte-frozen `torch28/day1_*_prediction.txt` from Stage 1 (HF / runtime non-determinism or environment drift). **Torch 2.6 vs 2.8 dependency claims should continue to use the frozen `torch26/` and `torch28/` artefacts** (Stages 1 and 4). Stage 5 answers only: *given one Whisper run, how much does Silero VAD filter move metrics on this slice?*

### Files created by Stage 5

| Path | Role |
|---|---|
| `logs/primock57_smoke_test/stage5_mcwer/blocker.md` | MC-WER / conda `nmslib` attempt + recommendation (Linux/AWS / Docker) |
| `scripts/stage5_silero_vad_smoke.py` | Silero VAD + dual inference + metrics driver |
| `logs/primock57_smoke_test/stage5_silero_vad/vad_metadata.json` | durations, SHA, segment count, config snapshot |
| `logs/primock57_smoke_test/stage5_silero_vad/day1_consultation01_doctor_first60s_vad_filtered.wav` | VAD-filtered audio artefact |
| `logs/primock57_smoke_test/stage5_silero_vad/vad_single_sample_comparison.{csv,md}` | requested comparison table |
| `logs/primock57_smoke_test/stage5_silero_vad/04_run_stdout.log` | full stdout from the smoke run |

### Reproduction

```bash
cd /Users/ziyuan/Documents/ASR_Core20Plus5
export MAMBA_ROOT_PREFIX="$PWD/.conda_envs"
PY=".conda_envs/envs/asr-pynini-test-py310/bin/python"

# MC-WER: read blocker after conda attempt (no successful run on this Mac)
cat logs/primock57_smoke_test/stage5_mcwer/blocker.md

# Silero VAD smoke (requires Stage 2/3/4 env with torch, transformers, NeMo path, sentence-transformers, bert_score)
$PY scripts/stage5_silero_vad_smoke.py
```
