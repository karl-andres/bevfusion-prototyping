# bevfusion-prototyping

Experiments for the EcoCAR CAV perception stack: does BEVFusion run for us, and can
one model do both 3D detection and map segmentation?

This repo is public. Datasets and checkpoints never go in it, only scripts and small
result files.

## How the loop works

The scripts are written on a Mac with no NVIDIA GPU, so none of the GPU steps have
been run by their author. Each step goes like this:

1. Run the step's script on the GPU machine.
2. Commit and push the `results/` folder it writes, whether it passed or failed.
3. A judge checks the pushed evidence against the criteria in `judge/`, which were
   written before the run.
4. The next step starts only when the judge passes the current one.

A failed run is useful. Push the logs and the fix comes back as a commit.

## Status

| Step | What | State |
|---|---|---|
| 0 | Machine probe | Ready to run |
| 1A | MIT checkpoints on nuScenes-mini | Ready, but run it only after the probe is pushed and reviewed: the GPU model decides whether this route works |
| 1B | MIT checkpoints on full nuScenes validation | Written after 1A passes and the probe shows the free disk |
| 1C | NVIDIA CUDA-BEVFusion (TensorRT) | Written after the probe shows the GPU model |
| 1D | Autoware lidar-only BEVFusion | Written after 1C |
| 2 | One model with detection and map heads | Blocked until step 1 passes |

## What the GPU machine needs

- An NVIDIA GPU with a current driver (`nvidia-smi` prints a table)
- Docker that can reach the GPU:
  - Windows: Docker Desktop with the WSL 2 backend, running
  - Linux: Docker plus the NVIDIA Container Toolkit
- About 25 GB of free disk for step 1A

## Step 0: probe the machine

Takes under a minute. Records the GPU model, memory, driver, OS, free disk and
whether Docker can reach the GPU. It records no computer name, username or paths.

Windows, in PowerShell:

```powershell
git clone https://github.com/karl-andres/bevfusion-prototyping.git
cd bevfusion-prototyping
powershell -ExecutionPolicy Bypass -File scripts\00_probe.ps1
git add results/00_probe
git commit -m "probe"
git push
```

Linux, or inside a WSL 2 shell:

```bash
git clone https://github.com/karl-andres/bevfusion-prototyping.git
cd bevfusion-prototyping
bash scripts/00_probe.sh
git add results/00_probe && git commit -m "probe" && git push
```

If the push does not work, paste the contents of `results/00_probe/probe.txt`
to the team instead.

## Step 1A: MIT checkpoints on nuScenes-mini

Wait for the probe to be reviewed first.

Windows, in PowerShell, with Docker Desktop running:

```powershell
powershell -ExecutionPolicy Bypass -File step1_mit\run.ps1
git add results/step1_mit
git commit -m "step 1A results"
git push
```

Linux:

```bash
bash step1_mit/run.sh
git add results/step1_mit && git commit -m "step 1A results" && git push
```

What it does, in order:

1. Builds a Docker image with the old stack the MIT code needs (Python 3.8,
   PyTorch 1.10.1, CUDA 11.3) and compiles the model's CUDA code.
2. Downloads three checkpoints from the MIT repo's links (0.4 GB) and nuScenes-mini
   with the map files from the public nuScenes bucket on AWS (4.6 GB). No login.
3. Evaluates camera+lidar detection, camera+lidar map segmentation and lidar-only
   detection on the 81 validation frames of nuScenes-mini.
4. Saves a few pictures of the predictions.

Everything lands in `results/step1_mit/`. `summary.txt` has the headline numbers.

If any stage fails, the script says which one and prints the end of its log. Push
`results/step1_mit/` anyway.

Where the data goes:

- Windows: a Docker volume named `bevfusion-data`, inside Docker's own disk.
  Remove it later with `docker volume rm bevfusion-data`.
- Linux: `data/` in the repo, or wherever `DATA_DIR` points:
  `DATA_DIR=/path/with/space bash step1_mit/run.sh`

## What has been checked without a GPU

- All download links answer, and the two fusion checkpoints match the hashes pinned
  in `step1_mit/in_container.sh`.
- The pinned Python packages install and import together on Ubuntu 20.04 with
  Python 3.8 (CPU build of PyTorch).
- The MIT code at its last commit does not match its own released detection
  checkpoint: the code feeds 6 depth channels into a layer the checkpoint stores
  with 1 input channel. The Dockerfile applies the two-line fix. Without it the
  detection model fails on the first frame.
- The PowerShell scripts parse without errors and the probe ran with stubbed Windows
  calls under PowerShell 7 on Linux.

Not checked anywhere yet: compiling the model's CUDA code, running any model, and
either PowerShell script on real Windows.

## Layout

```
scripts/00_probe.ps1       machine facts (Windows)
scripts/00_probe.sh        machine facts (Linux)
step1_mit/                 Dockerfile and scripts for step 1A
judge/step1_criteria.md    what counts as a pass, fixed before the run
results/                   evidence pushed back from the GPU machine
```
