# Step 1A verdict: PASS

Judged 2026-12-03 by an independent agent that was given the criteria file and the
results folder, not a conclusion. It read `results/step1_mit/` at commit `424bc77`
(run 4, pushed by the GPU machine's operator as `3949a5a`) and changed nothing.

Criteria 1 to 7 hold on the raw logs. Criterion 8 (pictures) is not met, which the
criteria file says does not block a pass.

| # | Criterion | Verdict | Evidence |
|---|---|---|---|
| 1 | GPU visible, compiled ops import, depth patch applied | PASS | `00_env.log`: `cuda available: True`, `RTX 4060 Laptop GPU`, `mmdet3d ops import: ok`, both flags `False` |
| 2 | Fusion checkpoints match pinned hashes | PASS | `01_checkpoints.log`: both `OK` |
| 3 | Three evaluations exit 0 and print metrics | PASS | `status.tsv`: 0 / 0 / 0; a metrics dict in each log |
| 4 | Ran on all 81 frames | PASS | Progress bars `0/81` to `81/81`; `03_infos.log`: 81 frames |
| 5 | Checkpoints load without missing or unexpected keys | PASS | No `missing`, `unexpected` or `mismatch` in any log |
| 6 | Scores above the sanity floors | PASS | Fusion detection 0.582 mAP / 0.584 NDS; lidar-only 0.541 / 0.565; map 0.719 mean IoU |
| 7 | Fusion not below lidar-only | PASS | +0.040 mAP |
| 8 | Pictures show boxes on vehicles, masks on roads | NOT MET (optional) | `20_viz` exit 1; no `viz/` folder |

The judge recomputed mAP and NDS from the per-class values, checked the log numbers
against `metrics_summary.json` (zero mismatches), and confirmed the regenerated
`summary.json` matches its own parse of the raw logs.

## What this does and does not show

It shows the released MIT checkpoints install, load cleanly and produce sensible
output on an 8 GB laptop GPU. It does not show the published accuracy: 81 frames
from 2 scenes are not comparable to the full validation set. That is step 1B.

## Weak points the judge flagged

1. The lidar-only checkpoint's hash was printed but not compared with anything.
   Now pinned too (`7f3f1f83...`, the same value on the GPU machine and in an
   independent download).
2. The pinned hashes are of the files as downloaded on 2026-12-03, not hashes
   published by MIT. `OK` means "same file both machines got".
3. Run 4 reused the checkpoints, dataset and info file from earlier runs, so it adds
   no new evidence for stages 01 to 03.
4. Three classes score zero. The metrics files cannot tell "no such boxes" from
   "none matched". The count of zero ground-truth boxes for those classes was done
   separately from the annotations and is recorded in the README, not in `results/`.
5. The map score on mini (0.719) is above the published full-validation figure
   (0.6295). Plausible for two scenes, and a reminder of how little mini says about
   accuracy.
6. The depth-input change in the Dockerfile alters the model's inputs on purpose. It
   restores the lidar behaviour the checkpoint was trained with; the scores support
   that, but it is a departure from the pinned MIT commit. The other patches only
   make the code import and run.
7. Detection scores moved slightly between runs 3 and 4 with no relevant change
   (fusion mAP 0.5811 to 0.5820). That nondeterminism matters for step 1B's
   0.5-point tolerance.
8. Fusion detection peaked at 7577 MiB of 8188 MiB and ran at about 0.9 frames per
   second in the unoptimised PyTorch path.
9. No picture exists yet for either model. The seventh patch (`metas=None`), which
   should fix that, has not run on a GPU.

## Addendum, run 5 (commit `f19a262`): pictures now exist

Not judged. This is the script author's own reading, added after the verdict above.

Run 5 used all seven patches. All eight stages exited 0, including `20_viz`, and
the scores match run 4 (fusion detection 0.582 mAP / 0.584 NDS, map 0.719 mean IoU,
lidar-only 0.541 / 0.565). `results/step1_mit/viz/` holds 20 downscaled pictures.
Three were opened, all from frame `1538984243446332` (a car park in Singapore):

- `det/camera-0`: boxes sit on the parked cars along both sides of the road, and a
  differently coloured box sits on the truck parked ahead on the left.
- `det/lidar`: boxes line up with the clusters of lidar points where parked cars
  are, in rows on both sides of the vehicle.
- `seg/map`: the predicted map shows a drivable lane with rows of car-park area
  beside it and a walkway edge, which fits the same scene.

That reading supports criterion 8. The other 17 pictures were not opened.
