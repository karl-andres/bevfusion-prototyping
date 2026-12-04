#!/usr/bin/env bash
# Step 1, MIT BEVFusion: build the environment and evaluate the released checkpoints
# on nuScenes-mini. For Linux (or a WSL2 shell) with an NVIDIA GPU and Docker.
# On Windows PowerShell use step1_mit\run.ps1 instead.
#
# Usage (from the repo root):
#   bash step1_mit/run.sh
#
# Downloads about 4.6 GB (dataset 4.2 GB, checkpoints 0.4 GB) and needs about 25 GB of
# disk in total, most of it the Docker image. Set DATA_DIR to put the dataset elsewhere:
#   DATA_DIR=/mnt/bigdisk/bev bash step1_mit/run.sh
#
# Safe to re-run: finished downloads and info files are reused.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
MODE="${MODE:-mini}"   # MODE=fullval runs step 1B: the full validation split
OUT="$ROOT/results/step1_mit"
if [ "$MODE" = fullval ]; then OUT="$ROOT/results/step1_mit_fullval"; fi
IMAGE=bevfusion-mit:step1

mkdir -p "$DATA_DIR" "$OUT"

echo ">>> Building $IMAGE (first build takes a while: it compiles CUDA code)"
docker build -t "$IMAGE" "$ROOT/step1_mit" 2>&1 | tee "$OUT/docker_build.log"

echo ">>> Running step 1 in the container"
docker run --rm --gpus all --shm-size 16g \
  -e "MODE=$MODE" \
  -v "$DATA_DIR":/data \
  -v "$OUT":/out \
  "$IMAGE" bash /step/in_container.sh
