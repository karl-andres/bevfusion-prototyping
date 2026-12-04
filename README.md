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
| 0 | Machine probe | Done. Docker installed, container sees the RTX 4060 |
| 1A | MIT checkpoints on nuScenes-mini | **Passed** (judged on run 4, `judge/verdicts/step1A.md`). Run 5 added the pictures: all eight stages exit 0. Nothing more to do here |
| 1B | MIT checkpoints on full nuScenes validation | Written, not yet run. Only after 1A passes. It is an overnight job: see below |
| 1C | NVIDIA CUDA-BEVFusion (TensorRT) | Ready, never run. **Next for the GPU machine** |
| 1D | Autoware lidar-only BEVFusion | Written after 1C |
| 2 | One model with detection and map heads | Blocked until step 1 passes |

## Probe review, 2026-12-03

| Item | Found | What it means |
|---|---|---|
| OS | Windows 11 Home, WSL 2 with Ubuntu | Fine |
| GPU | RTX 4060 Laptop, 8 GB, compute capability 8.9 | Expected to run the MIT stack. Whether the model fits in 8 GB is the first thing step 1A tells us |
| RAM | 15.7 GB | Tight. Step 1A now uses 2 data-loading workers instead of 4 |
| Disk | 228 GB free | Enough for step 1A |
| Docker | Installed after the first probe; second probe reads `CONTAINER_GPU: OK` | Step 1A can run |

**Next for the GPU machine:** `git pull`, then step 1A below, then step 1C.

If a step 1A stage ends with `Killed` or exit code 137, the container ran out of
RAM. Docker on Windows gets about half the machine's memory by default. To raise it,
create `%UserProfile%\.wslconfig` containing the two lines `[wsl2]` and `memory=12GB`,
run `wsl --shutdown`, start Docker Desktop again, and re-run.

## Step 1A, first run, 2026-12-03

What the pushed logs show:

| Stage | Result |
|---|---|
| Docker image build | Worked. The model's CUDA code compiled in about 6 minutes |
| `00_env` | PyTorch 1.10.1 (CUDA 11.3) sees the RTX 4060 Laptop and computes on it. The container has 7 GB of RAM |
| `01_checkpoints` | All three downloaded; both fusion checkpoints match the pinned hashes |
| `02_data` | nuScenes-mini and the map files downloaded, 5.6 GB, 16 minutes |
| `03_infos` | **Failed**: `ImportError: cannot import name 'feature_decorator_ext'` |

Cause: the MIT code imports a compiled radar-only module that its own `setup.py`
never builds, so `import mmdet3d.ops` fails at the last commit. Fix:
`step1_mit/patch_feature_decorator.py` replaces that import with a function that
raises if anything calls it. Nothing in the lidar or camera models does.

The same error appeared in `00_env.log`, yet that stage was recorded with exit
code 0. That was a bug in this repo's run script: a command failing in the middle of
one of the first four stages went unnoticed. Fixed in both run scripts. The first
run's `00_env` exit code should not be trusted; its log is accurate.

No model has run yet.

## Step 1A, second run, 2026-12-03

| Stage | Result |
|---|---|
| `00_env` | Passed, and this time the compiled modules import (`mmdet3d ops import: ok`) |
| `03_infos` | Passed: 81 validation and 323 training frames, map locations present |
| `10_det_fusion`, `11_seg_fusion`, `12_det_lidar` | **Failed** before loading a model: `ModuleNotFoundError: No module named 'flash_attn'` |
| `20_viz` | **Failed**: `No module named 'torchpack.utils.tqdm'` |

Both are again leftovers of the radar code: the radar encoder needs a package the
README never lists, and the visualizer imports a module that the released torchpack
does not contain. `step1_mit/patch_bevfusion.py` now carries all three import fixes.
A scan of every import in the MIT code against the packages installed in the
container found no other missing package on the evaluation path.

Still no model has run.

## Step 1A, fourth run, 2026-12-03: passed

nuScenes-mini, 81 validation frames, RTX 4060 Laptop 8 GB:

| Model | Score | Peak GPU memory | Stage time |
|---|---|---|---|
| Camera+lidar detection | 0.582 mAP / 0.584 NDS | 7577 MiB | 147 s |
| Camera+lidar map segmentation | 0.719 mean IoU | 6905 MiB | 91 s |
| Lidar-only detection | 0.541 mAP / 0.565 NDS | 6369 MiB | 68 s |

Map classes: drivable area 0.89, pedestrian crossing 0.81, car park 0.78, walkway
0.73, divider 0.59, stop line 0.52.

An independent judge passed step 1A on criteria 1 to 7; see
`judge/verdicts/step1A.md` for the evidence and the weak points it flagged. The
picture stage failed on the map model (`forward() takes 12 positional arguments but
13 were given`); the fix is in `patch_bevfusion.py` and has not run on a GPU yet.

Step 2 stays blocked until step 1B also passes.

## Step 1A, third run, 2026-12-03: detection works

First models to run on the GPU. nuScenes-mini, 81 validation frames, RTX 4060
Laptop 8 GB:

| Model | mAP | NDS | Peak GPU memory | Stage time |
|---|---|---|---|---|
| Camera+lidar detection (`bevfusion-det.pth`) | 0.581 | 0.583 | 7575 MiB | 94 s |
| Lidar-only detection (`lidar-only-det.pth`) | 0.541 | 0.565 | 5017 MiB | 63 s |

Per class, camera+lidar: car 0.93, pedestrian 0.93, bus 0.99, traffic cone 0.91,
truck 0.81, motorcycle 0.73, bicycle 0.53. Trailer, construction vehicle and barrier
score 0.00 in both models, which is what pulls the averages down: the two mini
validation scenes contain no boxes of those three classes (counted from the
annotations: car 2056, pedestrian 1260, motorcycle 233, truck 122, bicycle 44,
bus 41, traffic cone 37, the other three 0). Averaged over the seven classes that
are present, camera+lidar is 0.830 and lidar-only 0.773. None of these numbers is
comparable to the published full-validation ones.

Peak memory is the whole GPU's usage sampled every 2 s, so it includes memory
PyTorch reserved but may not have needed. Camera+lidar fits in 8 GB, with about
600 MiB to spare.

| Stage | Result |
|---|---|
| `11_seg_fusion` | **Failed** in data loading: `'dict' object has no attribute 'in_range_bev'`. The dataset passes raw radar records into a pipeline that never loads radar |
| `20_viz` | **Failed**: `get_cam_feats() takes 3 positional arguments but 4 were given`. The evaluation script only avoids this because its half-precision wrapper drops surplus arguments |

Both fixed in `step1_mit/patch_bevfusion.py`. `summary.txt` showed `null` for the
detection scores because the score line contains `nan` for absent classes and the
summary script could not read it; also fixed. The scores above come from
`metrics_summary.json`.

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

Run this once the probe prints `CONTAINER_GPU: OK`. The first run takes a while:
the image build downloads several GB and compiles CUDA code.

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

## Step 1B: MIT checkpoints on the full validation split

Only after step 1A passes. This is what lets us compare against the published
numbers (68.52 mAP / 71.38 NDS detection, 62.95 mIoU map), and it gives step 2 its
baseline.

```powershell
powershell -ExecutionPolicy Bypass -File step1_mit\run.ps1 -Mode fullval
git add results/step1_mit_fullval
git commit -m "step 1B results"
git push
```

Linux: `MODE=fullval bash step1_mit/run.sh`

The cost on the laptop, estimated from speeds measured in its own step 1A runs:

| Part | Basis | Estimate |
|---|---|---|
| Download | 182 GB at 5.2 MB/s (nuScenes-mini took 808 s for 4.2 GB) | about 10 hours |
| Info file | 6019 frames at 3.0 frames/s | about 35 minutes |
| Camera+lidar detection | 6019 frames at 0.92 frames/s | about 1.8 hours |
| Map segmentation | 6019 frames at 2.3 frames/s | about 45 minutes |
| Lidar-only detection | 6019 frames at 3.5 frames/s | about 30 minutes |
| **Total** | | **about 13 to 14 hours** |

These are extrapolations, not measurements. The download dominates, and the 5.2 MB/s
may have been the server's limit or the connection's; a faster line shortens it.

- nuScenes ships as ten ~30 GB parts with training and validation frames mixed.
  The script reads each archive as a stream and keeps only the files the 6019
  validation frames need. Roughly 30 GB should land on disk (an estimate; the run
  reports the real figure).
- It resumes: finished archives are marked and skipped on a re-run.
- **Raise Docker's memory first.** The container has 7 GB. Scoring loads the full
  nuScenes annotation tables, which are several GB on their own. Create
  `%UserProfile%\.wslconfig` with the two lines `[wsl2]` and `memory=12GB`, run
  `wsl --shutdown`, and start Docker Desktop again before launching.
- Plug the laptop in and switch off sleep.

A rented cloud GPU with a fast link would do the same job in a fraction of the
time. The script is the same there (`MODE=fullval bash step1_mit/run.sh`).

## Step 1C: NVIDIA CUDA-BEVFusion on TensorRT

Detection only. Builds TensorRT engines from NVIDIA's released models and runs them
on the single example frame from NVIDIA's repository. No dataset needed.

Windows, in PowerShell, with Docker Desktop running:

```powershell
powershell -ExecutionPolicy Bypass -File step1_nvidia\run.ps1
git add results/step1_nvidia
git commit -m "step 1C results"
git push
```

Linux: `bash step1_nvidia/run.sh`, then the same three git commands.

It downloads about 1 GB of models and a TensorRT base image of several GB, then
builds engines for three model variants, several minutes each. Results land in
`results/step1_nvidia/`, including one picture per variant.

One known risk: NVIDIA's sparse-convolution library lists three GPU generations as
supported and the RTX 4060 is a newer one. If the lidar part crashes, that is the
likely cause, and the logs will show it.

## What has been checked without a GPU

- All download links answer, and the two fusion checkpoints match the hashes pinned
  in `step1_mit/in_container.sh`.
- The pinned Python packages install and import together on Ubuntu 20.04 with
  Python 3.8 (CPU build of PyTorch).
- The MIT data-preparation script at its last commit cannot produce the files its
  own configs read: it writes them under a different name and folder, and leaves
  out the map location that map segmentation needs. `step1_mit/make_infos.py`
  replaces it and was run against the real nuScenes-mini metadata (81 validation
  frames, 323 training frames, location present), with stand-ins for the parts
  that need compiled CUDA code.
- `step1_mit/patch_bevfusion.py` was run against the real MIT source files and
  each result compiles as Python.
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
step1_nvidia/              Dockerfile and scripts for step 1C
judge/step1_criteria.md    what counts as a pass, fixed before the run
results/                   evidence pushed back from the GPU machine
```
