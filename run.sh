#!/bin/bash

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <dataset_directory> <output_directory>"
    exit 1
fi

DATASET_DIR="$1"
OUTPUT_DIR="$2"


# mkdir -p "$OUTPUT_DIR"/processed_audio


export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "Using dataset directory: $DATASET_DIR"
echo "Using output directory: $OUTPUT_DIR"
echo ""

echo "Running prepare_datasets.py..."
echo ""

python ./prepare_datasets.py \
    "$DATASET_DIR" \
    --output_dir "$OUTPUT_DIR"
