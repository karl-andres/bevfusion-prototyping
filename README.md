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
| 1A | MIT checkpoints on nuScenes-mini | Written. Hold until this row says ready: the package versions are still being test-built |
| 1B | MIT checkpoints on full nuScenes validation | Written after 1A passes and the probe shows the free disk |
| 1C | NVIDIA CUDA-BEVFusion (TensorRT) | Written after the probe shows the GPU model |
| 1D | Autoware lidar-only BEVFusion | Written after 1C |
| 2 | One model with detection and map heads | Blocked until step 1 passes |

## What the GPU machine needs

- Linux, or Windows with WSL2
- An NVIDIA GPU with a working driver (`nvidia-smi` prints a table)
- Docker, plus the NVIDIA Container Toolkit so containers can see the GPU
- About 25 GB of free disk for step 1A

## Step 0: probe the machine

```bash
git clone https://github.com/karl-andres/bevfusion-prototyping.git
cd bevfusion-prototyping
bash scripts/00_probe.sh
git add results/00_probe && git commit -m "probe" && git push
```

Takes under a minute. It records the GPU model, memory, driver, OS, free disk and
whether Docker can reach the GPU. It records no hostname, username or paths.

## Step 1A: MIT checkpoints on nuScenes-mini

Not ready yet, see the status table. Run step 0 first.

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

To keep the dataset on another disk: `DATA_DIR=/path/with/space bash step1_mit/run.sh`

## Two things already checked without a GPU

- All download links answer, and the two fusion checkpoints match the hashes pinned
  in `step1_mit/in_container.sh`.
- The MIT code at its last commit does not match its own released detection
  checkpoint: the code feeds 6 depth channels into a layer the checkpoint stores
  with 1 input channel. The Dockerfile applies the two-line fix. Without it the
  detection model crashes on the first frame.

## Layout

```
scripts/00_probe.sh        machine facts
step1_mit/                 Dockerfile and scripts for step 1A
judge/step1_criteria.md    what counts as a pass, fixed before the run
results/                   evidence pushed back from the GPU machine
```
