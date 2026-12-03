#!/usr/bin/env bash
# Collects the facts about this machine that decide which BEVFusion route can run on it.
# Writes results/00_probe/probe.txt. No hostname, username or home path is recorded:
# this repo is public.
#
# Usage (from the repo root):  bash scripts/00_probe.sh

set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/results/00_probe"
mkdir -p "$OUT"
F="$OUT/probe.txt"

section() { printf '\n===== %s =====\n' "$1"; }

{
  section "date (UTC)"
  date -u +"%Y-%m-%dT%H:%M:%SZ"

  section "os"
  uname -srm
  if [ -r /etc/os-release ]; then grep -E '^(NAME|VERSION|ID|VERSION_ID)=' /etc/os-release; fi
  if grep -qi microsoft /proc/version 2>/dev/null; then echo "WSL: yes"; else echo "WSL: no"; fi

  section "cpu / ram"
  if command -v nproc >/dev/null; then echo "cores: $(nproc)"; fi
  if [ -r /proc/meminfo ]; then grep -E '^(MemTotal|MemAvailable)' /proc/meminfo; fi

  section "disk free where this repo lives"
  df -h --output=avail,size,fstype "$ROOT" 2>/dev/null || df -h "$ROOT" | awk 'NR==1 || NR==2 {print $2, $4}'

  section "gpu"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap --format=csv 2>&1 \
      || nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv 2>&1
    nvidia-smi 2>&1 | grep -E "CUDA Version|Driver Version" | head -1
  else
    echo "nvidia-smi: NOT FOUND (no NVIDIA driver visible from this shell)"
  fi

  section "docker"
  if command -v docker >/dev/null; then
    docker --version 2>&1
    docker info --format 'server={{.ServerVersion}} os={{.OperatingSystem}} runtimes={{range $k, $v := .Runtimes}}{{$k}} {{end}}' 2>&1 | head -1
  else
    echo "docker: NOT FOUND"
  fi

  section "gpu inside a container"
  if command -v docker >/dev/null && command -v nvidia-smi >/dev/null; then
    if docker run --rm --gpus all nvidia/cuda:11.3.1-base-ubuntu20.04 \
         nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1; then
      echo "CONTAINER_GPU: OK"
    else
      echo "CONTAINER_GPU: FAILED (is the NVIDIA Container Toolkit installed?)"
    fi
  else
    echo "CONTAINER_GPU: SKIPPED (docker or nvidia-smi missing)"
  fi

  section "other tools"
  for t in git curl wget unzip tmux python3; do
    if command -v "$t" >/dev/null; then echo "$t: yes"; else echo "$t: NO"; fi
  done
} > "$F" 2>&1

cat "$F"
echo
echo "Wrote $F"
echo "Next: git add results/00_probe && git commit -m 'probe' && git push"
