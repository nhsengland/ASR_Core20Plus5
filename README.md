# NHSE ASR Core20PLUS5 

This repository contains the code for an end-to-end automatic speech recognition (ASR) pipeline designed to process healthcare related speech datasets and evaluate ASR model performance.

# Installation

**Python 3.10**

```bash
# Install Torch with Cuda
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# Install OLMoASR first if you are using it, to avoid datasets clash
pip install -e git+https://github.com/allenai/OLMoASR.git@8e8032b6f78f7e3a726851b98e1689e91b5395b9#egg=olmoasr

# Install other dependencies
pip install -r requirements.txt
```

Note: you will need unzip, git and ffmpeg system tools. For ubuntu users, the tools can be installed via apt:

```
sudo apt update
sudo apt install -y unzip ffmpeg git
```

Also, specific datasets used in this project require additional tools:
* Git LFS and SoX: required for the PriMock57 dataset (Korfatis et al., 2022). [Git LFS documentation.](https://git-lfs.com) [SoX documentation.](https://sourceforge.net/projects/sox)


For Ubuntu users, both tools can be installed via apt:

```
sudo apt update
sudo apt install git-lfs -y
git lfs install

sudo apt install sox libsox-fmt-all -y
```


# run

To process the datasets, run inference with ASR models, and calculate metrics from the project:

```bash
cd ASR_Core20Plus5 # Move to the repo root

./run.sh <DATASET_DIR> <OUTPUT_DIR>

```

DATASET_DIR is where the datasets are saved, and if it doesn't exist the datasets will downloaded and extracted here. OUTPUT_DIR is where the csv manifest, config, and results files will be saved.

# Whisper MC-confidence case study (clean pipeline)

For the NHS-oriented medical-concept confidence evaluation (Whisper + AUROC / calibration), use:

```bash
python run_case_study.py \
  --consultations day1_consultation01,day4_consultation06,day2_consultation09,day5_consultation02 \
  --mc_mode both --align_mode graded --device cuda
```

Optional flags: `--headline_arm {conf_mean,conf_last,conf_first,conf_min}` (arm used
for the calibration curve + quadrants) and `--calibration_bins {equalwidth,quantile}`
(equal-count quantile bins reduce per-bin noise at small N).

### Naming: "baseline" and "upstream"

Throughout this pipeline, **"baseline"** refers to functionality reused unchanged
from the upstream repo
[`nhsengland/ASR_Core20Plus5`](https://github.com/nhsengland/ASR_Core20Plus5):

- **`apply_baseline_norm`** (in `confidence_extraction_WP.py`) — applies the upstream
  **`pre_process_transcript`** (`dataset_prepare/custom_dataset.py`) to each hypothesis
  word so the hypothesis is normalised the same way as the reference before alignment,
  while preserving the token-level confidence captured at inference.
- **`mc_wer`** column — the upstream **`calc_mc_wer`** ("baseline MC-WER").
- **"baseline flat NER"** — the upstream whole-string scispaCy NER (`--mc_mode flat`),
  kept as comparison evidence against the segment-aware mode.

See [`PIPELINE.md`](PIPELINE.md) for stage modules, full PriMock57 upstream workflow (`prepare_datasets` → `process_audio` → `--manifest`), per-channel selection (`--channel patient|doctor|both`), and output artefacts. Legacy smoke/audit scripts live under [`archive/`](archive/README.md).

# dataset_prepare

Download and pre-process the [MSEABI](https://www.openslr.org/83/), [ESLTTS](https://github.com/mushanshanshan/ESLTTS?tab=readme-ov-file), [SPMIR](https://www.nature.com/articles/s41597-022-01423-1), [primock57](https://github.com/babylonhealth/primock57), and [TORGO](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html) datasets, including:

- filtering corrupt or empty audio files
- audio length filtering, e.g. identifying samples that are too short to contain speech (< 0.4 seconds)
- normalise transcripts (options: remove dysfluencies, [NEMO text normalisation](https://github.com/NVIDIA/NeMo-text-processing), lower case, remove punctuation, [BasicTextNormalizer](https://github.com/openai/whisper/blob/main/whisper/normalizers/basic.py)). Note: the BasicTextNormalizer normalises case and removes punctuation, therefore lower case and remove punctuation are not required if this is enabled. 

The datasets included and transcription normalisation steps can be modified in the config.yaml file. 

NOTE: 
- The TORGO dataset pre-processing is from https://github.com/WingZLeung/TTDS. Please refer to the repo for full details, and please cite the paper if you use the code to process the TORGO in your work.
- The [DIAC](https://dcapswoz.ict.usc.edu/) dataset was also processed as part of this project, but as the dataset is request only, url links in the prepare_DIAC python script have been redacted. Please see https://dcapswoz.ict.usc.edu/ r.e. requesting the dataset and License Agreement(s). Once this has been completed, you can update the prepare_DIAC.py file with the download url and process the dataset.


Use:

```bash
cd ASR_Core20Plus5 

python ./prepare_datasets.py <DATASET_DIR> --config_path <CONFIG_PATH> --output_dir <OUTPUT_DIR>

```

DATASET_DIR is where the datasets are saved, and if it doesn't exist the datasets will downloaded and extracted here. CONFIG_PATH is where the configs.yaml is saved, by default this is: "./configs.yaml". OUTPUT_DIR is where the csv manifests will be saved.


# process_audio

Apply audio processing steps to audio files. Currently available:

- Denoising:
    - [MetricGAN+](https://arxiv.org/abs/2104.03538).
    - [Noisereduce](https://github.com/timsainb/noisereduce).
- Voice Activity Detection (VAD)
    - [Silero](https://github.com/snakers4/silero-vad). Note: 'filter' mode will use VAD to filter non-speech frames, and 'segment' mode will also use VAD to segment audio to the 'chunk_length_sec' duration specified in the configs.
- Normalisation:
    - RMS, loudness and peak normalisation.

Audio processing steps can be toggled on and off with the 'enabled' flag in the .yaml file, and the above methods can be specified with the nested 'method' keys.

Use:
```bash
cd ASR_Core20Plus5 

python ./process_audio.py <DATASET_DIR> --config_path <CONFIG_PATH> --csv_dir <CSV_DIR> --output_dir <OUTPUT_DIR>

```

DATASET_DIR is the root dir of where your datasets are saved. CONFIG_PATH is where the configs.yaml is saved, by default this is: "./configs.yaml". CSV_DIR is where the .csv dataset manifests are saved. OUTPUT_DIR is where the new .csv manifests will be saved, with updated processed audio paths.  

To process audio for your own dataset(s): save a .csv to the CSV_DIR (the .csv will need to have an 'audio' column with audio paths). You will also need to add the dataset name to the array in the configs.yaml datasets key, and name the corresponding file saved in CSV_DIR as 'f{dataset name}.csv'.


# run_inference

Perform ASR inference on audio files. The pipeline inclues (and has been tested on):

- [WavLM](https://huggingface.co/docs/transformers/en/model_doc/wavlm), [Wav2Vec2](https://huggingface.co/docs/transformers/en/model_doc/wav2vec2), [HuBERT](https://huggingface.co/docs/transformers/en/model_doc/hubert), [Whisper](https://huggingface.co/docs/transformers/en/model_doc/whisper), and [OlMOASR](https://github.com/allenai/OLMoASR).

The ASR models included in run_inference can be modified in the ASR configs.  
Note: if a new ASR model ID is added to the configs['ASR']['ASR_models'] array it will default to [HF pipeline](https://huggingface.co/docs/transformers/en/main_classes/pipelines) with model=model ID. 

Use:
```bash
cd ASR_Core20Plus5 

python ./run_inference.py <DATASET_DIR> --config_path <CONFIG_PATH> --input_dir <INPUT_DIR> --output_dir <OUTPUT_DIR>

```

DATASET_DIR is the root dir of where your datasets are saved. CONFIG_PATH is where the configs.yaml is saved, by default this is: "./configs.yaml". INPUT_DIR is where the input .csv dataset manifests are saved. OUTPUT_DIR is where the new .csv manifests will be saved, with an updated 'prediction' column with the ASR transcripts.

To perform ASR inference on your own dataset(s): save a .csv to the CSV_DIR (the .csv will need to have an 'audio' column with audio paths, and a 'label' column with ground truth transcriptions). You will also need to add the dataset name to the array in the configs.yaml datasets key, and name the corresponding file saved in INPUT_DIR as 'f{dataset name}.csv'.


# calculate_metrics

Normalise prediction transcripts (as per configs) and extract medical concept tags. Calculate evaluation metrics on the results manifests output from ASR inference, including:
- word error rate (WER) (using [Jiwer](https://github.com/jitsi/jiwer)).
- medical concept WER (MC-WER).
- [RoBERTA large](https://huggingface.co/sentence-transformers/all-roberta-large-v1) sentence embedding cosine similarity.
- [BERTScore](https://github.com/Tiiiger/bert_score) F1 measure.

Use:
```bash
cd ASR_Core20Plus5 

python ./calculate_metrics.py <DATASET_DIR> -config_path <CONFIG_PATH> --results_dir <RESULTS_DIR> --output_dir <OUTPUT_DIR>
python ./calculate_semantic.py <DATASET_DIR> -config_path <CONFIG_PATH> --results_dir <RESULTS_DIR> --output_dir <OUTPUT_DIR>

```

DATASET_DIR is the root dir of where your datasets are saved. CONFIG_PATH is where the configs.yaml is saved, by default this is: "./configs.yaml". RESULTS_DIR is where the results .csv manifests from ASR inference are saved. OUTPUT_DIR is where (i) the new .csv manifests will be saved, with an updated 'norm_prediction' column with normalised prediction transcripts, and prediction medical concept word columns, and (ii) .csv results files.

Note: prediction transcript normalisation and extraction of medical concept tags are carried out in calculate_metrics.

To calculate metrics for your own results, specify RESULTS_DIR with where your .csv results files are saved (the .csv will need to have a 'label' column with reference transcriptions, and a 'prediciton' column with prediction transcripts. For MC-WER, the .csv will need to have reference medical concept tag columns).