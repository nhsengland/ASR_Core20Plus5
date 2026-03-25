# Pipeline Flow Documentation

## Overview

ASR_Core20Plus5 processes healthcare speech datasets through a three-stage pipeline: Dataset Preparation → Audio Processing → ASR Inference.

**Run the pipeline:**
```bash
./run.sh <DATASET_DIR> <OUTPUT_DIR>
```

**Configure:** Edit `configs.yaml` to control processing options.

---

## Complete Data Flow

```mermaid
flowchart TB
    User[👤 User runs ./run.sh] --> Input[DATASET_DIR + OUTPUT_DIR + configs.yaml]

    Input --> S1[Stage 1: Dataset Preparation]
    S1 --> S1a[Download/validate audio]
    S1a --> S1b[Normalize transcripts]
    S1b --> S1c[Extract medical terms]
    S1c --> Out1[📄 CSV: datasets/DATASET.csv<br/>Columns: audio, label, duration, med_terms]

    Out1 --> S2[Stage 2: Audio Processing<br/>Optional: denoise, VAD, normalize]
    S2 --> Out2[📄 CSV + 🔊 Audio: processed_audio/config_name/<br/>Columns: audio updated, original_wav added]

    Out2 --> S3[Stage 3: ASR Inference<br/>Run models from config]
    S3 --> Out3[📄 CSV: ASR_results/config_name/<br/>Columns: prediction, rtf, elapsed_s added]

    Out3 --> Final[✅ Results ready for analysis]

    style User fill:#e1f5ff
    style Out1 fill:#fff9e1
    style Out2 fill:#ffe1f5
    style Out3 fill:#f5e1ff
    style Final fill:#e8f5e9
```

---

## Output Directory Structure

```
OUTPUT_DIR/
├── datasets/
│   └── DATASET.csv (audio, label, duration, medical terms)
│
├── processed_audio/
│   └── {config_name}/
│       ├── DATASET/audio_files.wav
│       └── DATASET.csv (processed audio paths)
│
└── ASR_results/
    └── {config_name}/
        └── DATASET_MODEL.csv (predictions + metrics)
```

**Config name** is auto-generated from enabled options, e.g., `no_denoise_silero_filter_no_norm`
