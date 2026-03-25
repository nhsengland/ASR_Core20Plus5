# Pipeline Flow Documentation

## Quick Start

**Single command** - Run the entire pipeline:
```bash
./run.sh <DATASET_DIR> <OUTPUT_DIR>
```

**Individual stages** - Run with custom configurations:
```bash
# Stage 1: Dataset Preparation
python prepare_datasets.py <DATASET_DIR> --output_dir <OUTPUT_DIR>

# Stage 2: Audio Processing
python process_audio.py <DATASET_DIR> --csv_dir <CSV_DIR> --output_dir <OUTPUT_DIR>

# Stage 3: ASR Inference
python run_inference.py <DATASET_DIR> --output_dir <OUTPUT_DIR>
```

**Configuration** - Edit `configs.yaml` to control pipeline behavior.

---

## User Interaction Overview

```mermaid
flowchart TB
    subgraph User["👤 User Input"]
        datasets[DATASET_DIR<br/>Where datasets are/will be stored]
        output[OUTPUT_DIR<br/>Where results are saved]
        config[configs.yaml<br/>Pipeline configuration]
    end

    subgraph Pipeline["🔄 Pipeline Execution"]
        run[./run.sh or individual scripts]
    end

    subgraph Results["📊 Outputs"]
        csv1[CSV manifests]
        audio[Processed audio files]
        pred[ASR predictions + metrics]
    end

    datasets --> run
    output --> run
    config --> run

    run --> csv1
    run --> audio
    run --> pred

    style User fill:#e1f5ff
    style Pipeline fill:#fff4e1
    style Results fill:#e8f5e9
```

---

## Three-Stage Pipeline Flow

```mermaid
flowchart TB
    subgraph Input["📥 User Provides"]
        dir[DATASET_DIR]
        out[OUTPUT_DIR]
        cfg[configs.yaml]
    end

    subgraph Stage1["Stage 1: Dataset Preparation"]
        download[Download datasets<br/>if not present]
        validate[Validate audio files<br/>duration, SR, corruption]
        normalize[Normalize transcripts<br/>punctuation, numbers, etc]
        medical[Extract medical terms<br/>using scispaCy/UMLS]
    end

    subgraph Stage2["Stage 2: Audio Processing"]
        denoise{Denoise<br/>enabled?}
        vad{VAD<br/>enabled?}
        norm{Normalization<br/>enabled?}

        denoise_y[Apply MetricGAN+ or SNP]
        vad_filter[Filter non-speech]
        vad_segment[Segment audio chunks]
        norm_y[Apply peak/RMS/loudness]
    end

    subgraph Stage3["Stage 3: ASR Inference"]
        load[Load ASR models<br/>from config list]
        infer[Run batched inference<br/>on all datasets]
        metrics[Calculate RTF<br/>and elapsed time]
    end

    subgraph Outputs["📤 Generated Files"]
        out1[CSV: datasets/]
        out2[CSV + Audio:<br/>processed_audio/<br/>config_name/]
        out3[CSV with predictions:<br/>ASR_results/<br/>config_name/]
    end

    dir --> download
    cfg --> normalize
    download --> validate
    validate --> normalize
    normalize --> medical
    medical --> out1

    out1 --> denoise
    cfg --> denoise
    denoise -->|Yes| denoise_y
    denoise -->|No| vad
    denoise_y --> vad

    vad -->|filter mode| vad_filter
    vad -->|segment mode| vad_segment
    vad -->|disabled| norm
    vad_filter --> norm
    vad_segment --> norm

    norm -->|Yes| norm_y
    norm -->|No| out2
    norm_y --> out2

    out2 --> load
    cfg --> load
    load --> infer
    infer --> metrics
    metrics --> out3

    out --> out1
    out --> out2
    out --> out3

    style Input fill:#e1f5ff
    style Outputs fill:#e8f5e9
    style Stage1 fill:#fff9e1
    style Stage2 fill:#ffe1f5
    style Stage3 fill:#f5e1ff
```

---

## Stage 1: Dataset Preparation

### What It Does
Downloads, validates, and normalizes healthcare speech datasets. Extracts medical terminology from transcripts.

### User Configuration (`configs.yaml`)
```yaml
datasets: ['TORGO', 'MSEABI', 'ESLTTS', 'SPMIR', 'primock57']
sampling_rate: 16000

dataset:
  remove_hyphen: True
  remove_dysfluencies: True
  normalise_numbers: True
  lowercase: False
  remove_punctuation: False
  basictextnormalizer: True
```

### Data Flow
```mermaid
flowchart LR
    raw[Raw/Downloaded<br/>Datasets] --> check[Audio Validation]
    check --> filter[Filter by duration<br/>≥0.4s, valid SR]
    filter --> trans[Transcript<br/>Normalization]
    trans --> med[Medical Term<br/>Extraction]
    med --> csv1[(CSV Manifests<br/>OUTPUT_DIR/datasets/)]

    style raw fill:#ffebee
    style csv1 fill:#e8f5e9
```

### Output Structure
```
OUTPUT_DIR/
└── datasets/
    ├── TORGO.csv
    ├── MSEABI.csv
    ├── ESLTTS.csv
    ├── SPMIR.csv
    └── primock57.csv
```

**CSV Columns Created:**
- `audio` - path to audio file
- `label` - normalized transcript
- `duration` - audio length in seconds
- `med_terms`, `diseases`, `medications`, `procedures` - extracted medical concepts
- Dataset-specific metadata (speaker, dialect, condition, etc.)

---

## Stage 2: Audio Processing

### What It Does
Applies optional audio enhancement: denoising, voice activity detection, and normalization.

### User Configuration (`configs.yaml`)
```yaml
audio_processing:
  denoise:
    enabled: False
    method: MetricGAN+    # or 'SNP'

  vad:
    enabled: True
    method: Silero
    mode: filter          # 'filter' or 'segment'
    threshold: 0.3
    chunk_length_sec: 20

  normalisation:
    enabled: False
    method: RMS           # 'peak', 'RMS', or 'loudness'
```

### Configuration Impact Decision Tree
```mermaid
flowchart TD
    start[Audio File] --> d{denoise.enabled}

    d -->|True| dm{method?}
    dm -->|MetricGAN+| metric[Apply MetricGAN+]
    dm -->|SNP| snp[Apply SNP]

    d -->|False| v{vad.enabled}
    metric --> v
    snp --> v

    v -->|True| vm{mode?}
    vm -->|filter| vf[Remove non-speech]
    vm -->|segment| vs[Split into chunks<br/>~20s each]

    v -->|False| n{norm.enabled}
    vf --> n
    vs --> n

    n -->|True| nm{method?}
    nm -->|peak| np[Peak normalize to 0dB]
    nm -->|RMS| nr[RMS normalize]
    nm -->|loudness| nl[LUFS normalize]

    n -->|False| save[Save audio file]
    np --> save
    nr --> save
    nl --> save

    save --> csv2[(Update CSV)]

    style start fill:#e3f2fd
    style csv2 fill:#e8f5e9
    style d fill:#fff9c4
    style v fill:#fff9c4
    style n fill:#fff9c4
```

### Output Structure
```
OUTPUT_DIR/
└── processed_audio/
    └── {config_name}/              # e.g., "no_denoise_silero_filter_no_norm"
        ├── DATASET_NAME/
        │   └── [processed audio files]
        ├── TORGO.csv
        ├── MSEABI.csv
        └── configs.yaml
```

**CSV Columns Added/Modified:**
- `audio` - updated to point to processed audio
- `original_wav` - path to original audio file
- `vad_warning` - notes if VAD detected no speech

**Note:** If `vad.mode: segment`, one original audio may become multiple rows (one per segment).

---

## Stage 3: ASR Inference

### What It Does
Runs ASR models on processed audio and calculates performance metrics.

### User Configuration (`configs.yaml`)
```yaml
ASR:
  ASR_models:
    - "patrickvonplaten/wavlm-libri-clean-100h-large"
    - "facebook/wav2vec2-large-960h-lv60-self"
    - "facebook/hubert-large-ls960-ft"
    - "olmo-small"
    - "openai/whisper-large-v3"

  batch_size: 4
  chunk_length_s: 20
  whisper_generate_datasets: ['ESLTTS', 'TORGO', 'MSEABI']
```

### Data Flow
```mermaid
flowchart LR
    csv_in[(CSV from Stage 2)] --> loop[For each model]
    loop --> load[Load model]
    load --> infer[Batched inference]
    infer --> calc[Calculate RTF]
    calc --> csv_out[(CSV with predictions)]

    style csv_in fill:#e1f5ff
    style csv_out fill:#e8f5e9
```

### Output Structure
```
OUTPUT_DIR/
└── ASR_results/
    └── {config_name}/
        ├── TORGO_wavlm-libri-clean-100h-large.csv
        ├── TORGO_whisper-large-v3generate.csv
        ├── MSEABI_wavlm-libri-clean-100h-large.csv
        ├── ...
        └── configs.yaml
```

**CSV Columns Added:**
- `prediction` - ASR model transcription
- `rtf` - Real-Time Factor (processing time / audio duration)
- `elapsed_s` - total processing time in seconds

---

## Data Evolution Across Stages

```mermaid
flowchart TB
    subgraph Stage1["Stage 1 CSV"]
        s1[audio<br/>label<br/>duration<br/>med_terms<br/>diseases, medications, procedures<br/>speaker, dialect, etc.]
    end

    subgraph Stage2["Stage 2 CSV"]
        s2[audio ← updated path<br/>label<br/>duration<br/>original_wav ← NEW<br/>vad_warning ← NEW<br/>med_terms<br/>metadata...]
    end

    subgraph Stage3["Stage 3 CSV"]
        s3[audio<br/>label<br/>duration<br/>prediction ← NEW<br/>rtf ← NEW<br/>elapsed_s ← NEW<br/>original_wav<br/>metadata...]
    end

    s1 --> s2
    s2 --> s3

    style Stage1 fill:#fff9e1
    style Stage2 fill:#ffe1f5
    style Stage3 fill:#f5e1ff
```

---

## Configuration Impact on Directory Naming

Output directories are automatically named based on enabled audio processing options:

```mermaid
flowchart LR
    cfg[configs.yaml] --> d{denoise.enabled?}
    cfg --> v{vad.enabled?}
    cfg --> n{norm.enabled?}

    d -->|Yes| d1[method name]
    d -->|No| d2[no_denoise]

    v -->|Yes| v1[method_mode]
    v -->|No| v2[no_vad]

    n -->|Yes| n1[method name]
    n -->|No| n2[no_norm]

    d1 & d2 --> combine
    v1 & v2 --> combine
    n1 & n2 --> combine

    combine[Concatenate with _] --> dir[Directory Name]

    style dir fill:#e8f5e9
```

**Examples:**
- `no_denoise_silero_filter_no_norm` - Only VAD filtering enabled
- `metricgan_silero_segment_rms` - All three enabled
- `no_denoise_no_vad_peak` - Only peak normalization

---

## Complete Directory Structure Example

```
OUTPUT_DIR/
├── datasets/
│   ├── TORGO.csv
│   ├── TORGO_report.txt
│   ├── TORGO_unique_words.txt
│   ├── MSEABI.csv
│   └── ...
│
├── processed_audio/
│   └── no_denoise_silero_filter_no_norm/
│       ├── TORGO/
│       │   ├── speaker1_utterance1.wav
│       │   └── ...
│       ├── MSEABI/
│       │   └── ...
│       ├── TORGO.csv
│       ├── MSEABI.csv
│       └── configs.yaml
│
└── ASR_results/
    └── no_denoise_silero_filter_no_norm/
        ├── TORGO_wavlm-libri-clean-100h-large.csv
        ├── TORGO_whisper-large-v3generate.csv
        ├── MSEABI_wavlm-libri-clean-100h-large.csv
        ├── MSEABI_whisper-large-v3generate.csv
        └── configs.yaml
```

---

## Key Files Reference

**Pipeline Scripts:**
- `prepare_datasets.py` - Stage 1 orchestrator
- `process_audio.py` - Stage 2 audio processing
- `run_inference.py` - Stage 3 ASR inference
- `run.sh` - End-to-end execution script

**Configuration:**
- `configs.yaml` - Main configuration file
- Controls datasets, processing steps, and ASR models

**Core Modules:**
- `dataset_prepare/custom_dataset.py` - Shared utilities for validation, normalization, medical term extraction
- `dataset_prepare/prepare_*.py` - Dataset-specific download and preparation scripts
