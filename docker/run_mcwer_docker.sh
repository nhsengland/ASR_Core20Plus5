#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PLATFORM="${DOCKER_PLATFORM:-linux/amd64}"
IMAGE="${MCWER_IMAGE:-asr-mcwer:latest}"

echo "Building $IMAGE (platform=$PLATFORM)..."
docker build --platform "$PLATFORM" -f docker/Dockerfile.mcwer -t "$IMAGE" .

echo "Running MC-WER (mounts repo -> /workspace; writes logs/mc_wer_standalone/)..."
docker run --rm \
  --platform "$PLATFORM" \
  -v "$ROOT:/workspace" \
  -w /workspace \
  "$IMAGE" \
  python scripts/run_mc_wer_standalone.py

echo "Done. See logs/mc_wer_standalone/mc_wer_results.json"
