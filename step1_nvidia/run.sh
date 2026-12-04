#!/usr/bin/env bash
# Step 1C, NVIDIA CUDA-BEVFusion: build TensorRT engines from NVIDIA's released models
# and run them on the example frame from their repository. For Linux (or a WSL2
# shell) with an NVIDIA GPU and Docker. On Windows PowerShell use
# step1_nvidia\run.ps1 instead.
#
# Usage (from the repo root):
#   bash step1_nvidia/run.sh
#
# Downloads about 1 GB of models, plus a TensorRT base image of several GB on the
# first run. Building the engines takes several minutes per model variant. Set
# DATA_DIR to keep the models elsewhere:
#   DATA_DIR=/mnt/bigdisk/bev bash step1_nvidia/run.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
OUT="$ROOT/results/step1_nvidia"
IMAGE=bevfusion-nvidia:step1

mkdir -p "$DATA_DIR" "$OUT"

echo ">>> Building $IMAGE"
docker build -t "$IMAGE" "$ROOT/step1_nvidia" 2>&1 | tee "$OUT/docker_build.log"

echo ">>> Running step 1C in the container"
docker run --rm --gpus all --shm-size 8g \
  -v "$DATA_DIR":/data \
  -v "$OUT":/out \
  "$IMAGE" bash /step/in_container.sh
