# NHSE ASR Core20PLUS5 

Details of the project.

# Installation

**Python 3.10**

The following dependencies are required:

```bash
# dependencies for prepare_dataset
pip install soundfile librosa tqdm pandas "numpy<2" PyYAML TextGrid scispacy nemo_text_processing gdown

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

Download and pre-process the MSEABI, ESLTTS, SPMIR, primock57, TORGO datasets, including:

- filtering corrupt or empty audio files
- audio length filtering, e.g. identifying samples that are too short to contain speech (< 0.4 seconds)
- normalise transcripts (remove punctuation, )

The datasets and pre-processing steps can be modified in the config.yaml file. 

NOTE: 
- The TORGO pre-processing is from https://github.com/WingZLeung/M-TTDS. Please refer to the repo for full details, and please cite the paper if you use the code in your work.
- The DIAC dataset was also processed as part of this project, but as the dataset is request only. Please contact daicwoz@ict.usc.edu r.e. requesting the dataset and License Agreement(s). Once this has been completed, you can update the prepare_DIAC.py file with the download url and process the dataset.



```bash
cd ASR_Core20Plus5 

python ./prepare_datasets.py <DATASET_DIR> --output_dir <OUTPUT_DIR>

```