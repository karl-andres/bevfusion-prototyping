# Step 1 pass criteria

Written before any result exists, so the bar cannot move to fit the numbers. The
judge reads only the files under `results/` and decides PASS or FAIL for each part.
Step 2 starts only after 1A and 1B pass.

A claim counts only if a committed file shows it. "It ran fine" in a message is not
evidence.

## 1A. MIT checkpoints run (nuScenes-mini)

Evidence: `results/step1_mit/` (`status.tsv`, `00_env.log`, `01_checkpoints.log`,
`10_det_fusion.log`, `11_seg_fusion.log`, `12_det_lidar.log`, `summary.json`, `viz/`).

All of these must hold:

1. `00_env.log` shows `cuda available: True`, a named GPU, `mmdet3d ops import: ok`,
   and both depth-input patch lines reading `False`.
2. `01_checkpoints.log` shows the sha256 check `OK` for `bevfusion-det.pth` and
   `bevfusion-seg.pth`.
3. Stages `10_det_fusion`, `11_seg_fusion` and `12_det_lidar` have exit code 0 in
   `status.tsv`, and each log ends with a metrics dict.
4. The evaluation ran on 81 frames (the full mini_val split), visible in the logs.
5. Each log shows the checkpoint loading without missing or unexpected keys. A
   "missing keys" or "size mismatch" warning is a FAIL even if metrics print.
6. Metrics are in a sane range for a working model on mini_val:
   - camera+lidar detection: mAP >= 0.45 and NDS >= 0.50
   - lidar-only detection: mAP >= 0.40 and NDS >= 0.45
   - camera+lidar map segmentation: mean IoU >= 0.30
   These floors are deliberately loose. mini_val is 2 scenes, some classes are
   absent, and no published mini numbers exist. They catch a broken model
   (near-zero scores), not a slightly weak one.
7. Camera+lidar detection mAP is not below lidar-only mAP by more than 0.03.
   Fusion scoring clearly under lidar-only means the camera branch is broken.
8. `viz/` holds images where predicted boxes sit on visible vehicles and the map
   masks follow the road. Optional: if the viz stage failed but 1 to 7 hold, 1A
   still passes and the judge notes it.

1A proves the code installs and the checkpoints produce sensible output. It does not
prove the published accuracy.

## 1B. MIT checkpoints reproduce the published numbers (full nuScenes validation)

Evidence: `results/step1_mit_fullval/`, same files as 1A minus `viz/`, 6019
validation frames. `02_data.log` must end with every validation file present
(`validation files present: N of N`).

| Model | Metric | Published | Pass if within |
|---|---|---|---|
| Camera+lidar detection | mAP / NDS | 68.52 / 71.38 | 0.5 points each |
| Lidar-only detection | mAP / NDS | 64.68 / 69.28 | 0.5 points each |
| Camera+lidar map segmentation | mean IoU | 62.95 | 1.0 point |

These numbers become the baseline step 2 is compared against.

## 1C. NVIDIA CUDA-BEVFusion runs (TensorRT)

Evidence: `results/step1_nvidia/` (`status.tsv`, `00_env.log`, `02_configure.log`,
`03_build.log`, one log and one `cuda-bevfusion-<model>-<precision>.jpg` per
variant, `engine_logs/`).

Three variants are attempted: `resnet50int8` (int8), `resnet50` (fp16), `swint`
(fp16). 1C passes if at least one variant meets all of these, and the judge reports
each variant separately:

1. Stages `00_env` to `03_build` have exit code 0.
2. All four TensorRT engines (`camera.backbone`, `camera.vtransform`, `fuser`,
   `head.bbox`) built for the variant.
3. The variant's stage has exit code 0 and its log shows per-stage timings for the
   repeated forward passes.
4. The output image exists and shows boxes on visible vehicles in the camera views
   and the lidar view. Boxes scattered at random, or none at all, is a FAIL.
5. The log records the GPU model and the peak GPU memory.

Known risk recorded before the run: NVIDIA's sparse-convolution library lists
sm_80, sm_86 and sm_87 as supported, and the test GPU is sm_89. A crash or garbage
output from the lidar backbone would point there.

This is one frame, so it shows the TensorRT path deploys and runs. It gives timing
on this GPU but no accuracy number.

## 1D. Autoware lidar-only BEVFusion runs

Evidence: `results/step1_autoware/`.

1. The TensorRT engine builds from Autoware's `bevfusion_lidar.onnx`.
2. The node publishes detected objects when fed a recorded point cloud.
3. Object count and positions are plausible for the scene.

Autoware's weights were trained on TIER IV's own data and sensor layout, with five
classes. No accuracy number is expected here, only that it deploys and runs.

## What the judge reports

For each part: PASS or FAIL, the file and line behind each criterion, and anything
that looks wrong even if no criterion covers it.
