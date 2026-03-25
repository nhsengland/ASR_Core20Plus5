# NHSE ASR Core20PLUS5

This repository contains the code for an end-to-end ASR (Automatic Speech Recognition) pipeline designed to process healthcare speech datasets and evaluate ASR model performance.

## Documentation

📖 **[Pipeline Flow Documentation](docs/PIPELINE_FLOW.md)** - Visual guide to understanding how data flows through the three-stage pipeline (Dataset Preparation → Audio Processing → ASR Inference), with Mermaid diagrams showing user interaction points and data transformations.

# Installation

**Python 3.10**

The following dependencies are required:

```bash
# dependencies for prepare_dataset
pip install soundfile librosa tqdm pandas "numpy<2" PyYAML TextGrid scispacy nemo_text_processing gdown whisper_normalizer

# additional dependencies for audio processing
pip install speechbrain pyloudnorm transformers 
conda install pytorch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 pytorch-cuda=12.4 -c pytorch -c nvidia -y

# additional dependencies for run_inference
pip install datasets evaluate jiwer pyctcdecode https://github.com/kpu/kenlm/archive/master.zip
```

Alternatively:
```bash
cd ASR_Core20Plus5 # Move to the repo root

pip install -r requirements.txt
```

Specific datasets used in this project require additional tools:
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


# dataset_prepare

Download and pre-process the [MSEABI](https://www.openslr.org/83/), [ESLTTS](https://github.com/mushanshanshan/ESLTTS?tab=readme-ov-file), [SPMIR](https://www.nature.com/articles/s41597-022-01423-1), [primock57](https://github.com/babylonhealth/primock57), and [TORGO](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html) datasets, including:

- filtering corrupt or empty audio files
- audio length filtering, e.g. identifying samples that are too short to contain speech (< 0.4 seconds)
- normalise transcripts (remove punctuation, normalise case, normalise numbers, remove dysfluencies)

The datasets included and transcription normalisation steps can be modified in the config.yaml file. 

NOTE: 
- The TORGO dataset pre-processing is from https://github.com/WingZLeung/M-TTDS. Please refer to the repo for full details, and please cite the paper if you use the code to process the TORGO in your work.
- The [DIAC](https://dcapswoz.ict.usc.edu/) dataset was also processed as part of this project, but as the dataset is request only, url links in the prepare_DIAC python script have been redacted. Please see https://dcapswoz.ict.usc.edu/ r.e. requesting the dataset and License Agreement(s). Once this has been completed, you can update the prepare_DIAC.py file with the download url and process the dataset.


Use:

```bash
cd ASR_Core20Plus5 

python ./prepare_datasets.py <DATASET_DIR> --output_dir <OUTPUT_DIR>

```

DATASET_DIR is where the datasets are saved, and if it doesn't exist the datasets will downloaded and extracted here. OUTPUT_DIR is where the csv manifests will be saved.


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

python ./process_audio.py <DATASET_DIR> --csv_dir <CSV_DIR> --output_dir <OUTPUT_DIR>

```

DATASET_DIR is the root dir of where your datasets are saved. CSV_DIR is where the .csv dataset manifests are saved. OUTPUT_DIR is where the new .csv manifests will be saved, with updated processed audio paths.  

To process audio for your own dataset(s): save a .csv to the CSV_DIR (the .csv will need to have an 'audio' column with audio paths). You will also need to add the dataset name to the array in the configs.yaml datasets key, and name the corresponding file saved in CSV_DIR as 'f{dataset name}.csv'.


# run_inference

Perform ASR inference on audio files. The pipeline inclues (and has been tested on):

- [WavLM](https://huggingface.co/docs/transformers/en/model_doc/wavlm), [Wav2Vec2](https://huggingface.co/docs/transformers/en/model_doc/wav2vec2), [HuBERT](https://huggingface.co/docs/transformers/en/model_doc/hubert), [Whisper](https://huggingface.co/docs/transformers/en/model_doc/whisper), and [OlMOASR](https://github.com/allenai/OLMoASR).

The ASR models included in run_inference can be modified in the ASR configs.  
Note: if a new ASR model ID is added to the configs['ASR']['ASR_models'] array it will default to [HF pipeline](https://huggingface.co/docs/transformers/en/main_classes/pipelines) with model=model ID. 

Use:
```bash
cd ASR_Core20Plus5 

python ./run_inference.py <DATASET_DIR> --input_dir <INPUT_DIR> --output_dir <OUTPUT_DIR>

```

DATASET_DIR is the root dir of where your datasets are saved. INPUT_DIR is where the input .csv dataset manifests are saved. OUTPUT_DIR is where the new .csv manifests will be saved, with an updated 'prediction' column with the ASR transcripts.

To perform ASR inference on your own dataset(s): save a .csv to the CSV_DIR (the .csv will need to have an 'audio' column with audio paths, and a 'label' column with ground truth transcriptions). You will also need to add the dataset name to the array in the configs.yaml datasets key, and name the corresponding file saved in INPUT_DIR as 'f{dataset name}.csv'.