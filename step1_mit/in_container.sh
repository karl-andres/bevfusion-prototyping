#!/usr/bin/env bash
# Step 1, MIT BEVFusion: run the released checkpoints on nuScenes and record evidence.
# Runs INSIDE the bevfusion-mit:step1 container (started by step1_mit/run.sh on
# Linux or step1_mit/run.ps1 on Windows).
#   /data  persistent: checkpoints and dataset (not committed)
#   /out   results/step1_mit or results/step1_mit_fullval (committed, small files only)
#   /step  this script and its helpers, copied into the image at build time
#
# MODE=mini (default)  step 1A: nuScenes-mini, 81 validation frames, 4 GB download.
# MODE=fullval         step 1B: the full validation split, 6019 frames. Streams about
#                      182 GB of archives and keeps only the validation files.

set -u
BEV=/opt/bevfusion
OUT=/out
DATA=/data
MODE="${MODE:-mini}"
case "$MODE" in
  mini)    NUSC="$DATA/nuscenes-mini";    VERSION=v1.0-mini;     EXPECT_FRAMES=81 ;;
  fullval) NUSC="$DATA/nuscenes-fullval"; VERSION=v1.0-trainval; EXPECT_FRAMES=6019 ;;
  *) echo "MODE must be mini or fullval, got '$MODE'"; exit 2 ;;
esac
CKPT="$DATA/pretrained"
S3=https://motional-nuscenes.s3.amazonaws.com/public/v1.0

CFG_DET=configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml
CFG_SEG=configs/nuscenes/seg/fusion-bev256d2-lss.yaml
CFG_LIDAR=configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml

# Data-loading worker processes. The MIT default is 4; each one holds its own copy of
# the dataset tables and, for map segmentation, of the four nuScenes maps. Two keeps
# memory within reach of a 16 GB machine where Docker gets about half.
WORKERS="${WORKERS:-2}"

# mpirun refuses to run as root unless told twice.
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

mkdir -p "$OUT" "$CKPT" "$NUSC"
# Everything printed from here on is also kept in run.log.
exec > >(tee "$OUT/run.log") 2>&1
STATUS="$OUT/status.tsv"
printf 'stage\texit_code\tseconds\n' > "$STATUS"

# stage <name> <function>: full output goes to $OUT/<name>.log, exit code to status.tsv.
# Never call this as `stage ... || something`: bash switches `set -e` off for
# everything on the left of ||, including inside the function, so a command failing
# in the middle of a stage would go unnoticed. Check $LAST_RC on the next line instead.
stage() {
  local name="$1"; shift
  local t0=$SECONDS
  echo "=== [$name] start $(date -u +%H:%M:%SZ)"
  ( set -e; "$@" ) > "$OUT/$name.log" 2>&1
  local rc=$?
  LAST_RC=$rc
  printf '%s\t%s\t%s\n' "$name" "$rc" "$((SECONDS - t0))" >> "$STATUS"
  echo "=== [$name] exit=$rc after $((SECONDS - t0))s"
  if [ "$rc" -ne 0 ]; then tail -n 30 "$OUT/$name.log"; fi
  return "$rc"
}

env_info() {
  nvidia-smi
  echo "container cpu cores: $(nproc)"
  free -g | sed -n 1,2p
  echo "data-loading workers: $WORKERS"
  echo "mode: $MODE | dataset version: $VERSION | expected validation frames: $EXPECT_FRAMES"
  python - <<'PY'
import torch, mmcv, mmdet, numpy, numba, PIL
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("torch arch list:", torch.cuda.get_arch_list())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0),
          "| %.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 2**30))
    x = torch.randn(64, 64, device="cuda")
    print("gpu matmul ok:", float((x @ x).sum()) == float((x @ x).sum()))
print("mmcv", mmcv.__version__, "| mmdet", mmdet.__version__, "| numpy", numpy.__version__,
      "| numba", numba.__version__, "| Pillow", PIL.__version__)
import mmdet3d
from mmdet3d.ops import bev_pool, Voxelization  # the custom CUDA ops BEVFusion depends on
print("mmdet3d ops import: ok")
PY
  echo "bevfusion commit: $(cat "$BEV/COMMIT")"
  echo "depth-input patch (both must read False):"
  grep -nE "^\s+(height_expand|add_depth_features)=" "$BEV/mmdet3d/models/vtransforms/base.py"
  pip freeze
}

fetch() {  # fetch <file> <url>: download once, atomically
  if [ ! -s "$1" ]; then wget -nv -O "$1.part" "$2" && mv "$1.part" "$1"; fi
}

get_checkpoints() {
  cd "$CKPT"
  fetch bevfusion-det.pth  "https://www.dropbox.com/scl/fi/ulaz9z4wdwtypjhx7xdi3/bevfusion-det.pth?rlkey=ovusfi2rchjub5oafogou255v&dl=1"
  fetch bevfusion-seg.pth  "https://www.dropbox.com/scl/fi/8lgd1hkod2a15mwry0fvd/bevfusion-seg.pth?rlkey=2tmgw7mcrlwy9qoqeui63tay9&dl=1"
  fetch lidar-only-det.pth "https://www.dropbox.com/scl/fi/b1zvgrg9ucmv0wtx6pari/lidar-only-det.pth?rlkey=fw73bmdh57jxtudw6osloywah&dl=1"
  ls -l
  sha256sum bevfusion-det.pth bevfusion-seg.pth lidar-only-det.pth
  # Hashes of the files as downloaded on 2026-12-03, not hashes published by MIT.
  # A mismatch means the upstream file changed since then.
  sha256sum -c - <<'SUMS'
ee0a389213922343508db40dff0ec04767b36d8f512da34b093939c37aaf2122  bevfusion-det.pth
4c049b596c23f81227ae139cac09914cc3a45474f4861134817233236d37c9ac  bevfusion-seg.pth
7f3f1f83754752ea2091543d010a87109d724dc48512a6258c31ef6545619a0e  lidar-only-det.pth
SUMS
}

get_map_expansion() {
  if [ ! -f "$NUSC/maps/expansion/boston-seaport.json" ]; then
    fetch "$DATA/map-expansion.zip" "$S3/nuScenes-map-expansion-v1.3.zip"
    unzip -q -o "$DATA/map-expansion.zip" -d "$NUSC/maps"
    rm -f "$DATA/map-expansion.zip"
  fi
}

get_data_mini() {
  cd "$NUSC"
  if [ ! -d v1.0-mini ] || [ ! -d samples ] || [ ! -d sweeps ]; then
    fetch "$DATA/v1.0-mini.tgz" "$S3/v1.0-mini.tgz"
    tar -xzf "$DATA/v1.0-mini.tgz" -C "$NUSC"
    rm -f "$DATA/v1.0-mini.tgz"
  fi
  get_map_expansion
  ls "$NUSC" "$NUSC/maps"
  echo "samples: $(find "$NUSC/samples" -type f | wc -l) files | sweeps: $(find "$NUSC/sweeps" -type f | wc -l) files"
  du -sh "$NUSC"
}

# The full dataset mixes training and validation frames across ten ~30 GB parts and
# would not fit on a 228 GB disk next to everything else. This works out exactly which
# files the 6019 validation frames need, then reads each archive as a stream and keeps
# only those. Finished archives are marked, so an interrupted run resumes.
get_data_fullval() {
  set -o pipefail
  cd "$NUSC"
  if [ ! -s v1.0-trainval/sample.json ]; then
    echo "$(date -u +%H:%M:%SZ) metadata and base maps"
    curl -sfL "$S3/v1.0-trainval_meta.tgz" | tar -xzf - -C "$NUSC"
  fi
  get_map_expansion

  mkdir -p "$BEV/data"
  ln -sfn "$NUSC" "$BEV/data/nuscenes"
  if [ ! -s "$NUSC/val_files.txt" ]; then
    ( cd "$BEV" && python /step/make_infos.py --root ./data/nuscenes --version "$VERSION" \
        --val-only --no-file-check --list-files "$NUSC/val_files.txt.part" )
    mv "$NUSC/val_files.txt.part" "$NUSC/val_files.txt"
    # The info file written here is kept and reused by stage 03. It was built before
    # the sensor files existed; the check at the end of this stage confirms that
    # every file it references has since arrived.
  fi
  echo "files needed by the validation frames: $(wc -l < "$NUSC/val_files.txt")"

  local kind part name marker attempt ok
  for kind in blobs_radar keyframes blobs_lidar; do
    for part in 01 02 03 04 05 06 07 08 09 10; do
      name="v1.0-trainval${part}_${kind}.tgz"
      marker="$NUSC/.fetched_$name"
      if [ -f "$marker" ]; then echo "already done: $name"; continue; fi
      ok=0
      for attempt in 1 2 3; do
        echo "$(date -u +%H:%M:%SZ) streaming $name (attempt $attempt)"
        if curl -sfL "$S3/$name" | python /step/fetch_listed_files.py "$NUSC/val_files.txt" "$NUSC"; then
          ok=1; break
        fi
      done
      if [ "$ok" -ne 1 ]; then echo "giving up on $name"; return 1; fi
      touch "$marker"
    done
  done

  python - "$NUSC" <<'PY'
import os, sys
root = sys.argv[1]
wanted = [l.strip() for l in open(os.path.join(root, "val_files.txt")) if l.strip()]
missing = [p for p in wanted if not os.path.isfile(os.path.join(root, p))]
print("validation files present: %d of %d" % (len(wanted) - len(missing), len(wanted)))
for p in missing[:10]:
    print("  missing:", p)
sys.exit(1 if missing else 0)
PY
  du -sh "$NUSC"
}

get_data() {
  if [ "$MODE" = fullval ]; then get_data_fullval; else get_data_mini; fi
}

make_infos() {
  mkdir -p "$BEV/data"
  ln -sfn "$NUSC" "$BEV/data/nuscenes"
  cd "$BEV"
  # /step/make_infos.py replaces the MIT tools/create_data.py, which at this commit
  # writes the files under the wrong name and without the map location.
  if [ ! -s data/nuscenes/nuscenes_infos_val.pkl ]; then
    if [ "$MODE" = fullval ]; then
      python /step/make_infos.py --root ./data/nuscenes --version "$VERSION" --val-only
    else
      python /step/make_infos.py --root ./data/nuscenes --version "$VERSION"
    fi
  fi
  ls -l data/nuscenes/*.pkl
  python - "$EXPECT_FRAMES" <<'PY'
import pickle, sys
d = pickle.load(open("data/nuscenes/nuscenes_infos_val.pkl", "rb"))
i = d["infos"][0]
print("val infos:", len(d["infos"]), "frames | version", d["metadata"]["version"])
print("first frame location:", i["location"], "| lidar sweeps:", len(i["sweeps"]), "| cameras:", len(i["cams"]))
assert len(d["infos"]) == int(sys.argv[1]), "expected %s validation frames" % sys.argv[1]
PY
}

run_eval() {  # run_eval <name> <config> <checkpoint> <metric>
  cd "$BEV"
  # Sample GPU memory every 2 s while the evaluation runs, to learn the peak.
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done ) \
    > "/tmp/gpu_mem_$1.txt" 2>/dev/null &
  local sampler=$!
  local rc=0
  torchpack dist-run -np 1 python tools/test.py "$2" "$3" --eval "$4" \
    --eval-options "jsonfile_prefix=$OUT/$1" \
    --cfg-options "data.workers_per_gpu=$WORKERS" || rc=$?
  kill "$sampler" 2>/dev/null || true
  echo "peak GPU memory used during this stage (MiB): $(sort -n "/tmp/gpu_mem_$1.txt" | tail -n 1)"
  return "$rc"
}

viz() {
  cd "$BEV"
  rm -rf /tmp/viz
  torchpack dist-run -np 1 python tools/visualize.py "$CFG_DET" --mode pred \
    --checkpoint "$CKPT/bevfusion-det.pth" --bbox-score 0.3 --out-dir /tmp/viz/det \
    --data.workers_per_gpu "$WORKERS"
  torchpack dist-run -np 1 python tools/visualize.py "$CFG_SEG" --mode pred \
    --checkpoint "$CKPT/bevfusion-seg.pth" --out-dir /tmp/viz/seg \
    --data.workers_per_gpu "$WORKERS"
  python /step/shrink_viz.py /tmp/viz "$OUT/viz"
}

stage 00_env         env_info
[ "$LAST_RC" -eq 0 ] || { echo "Environment is broken; stopping."; exit 1; }
stage 01_checkpoints get_checkpoints
[ "$LAST_RC" -eq 0 ] || { echo "Checkpoints missing; stopping."; exit 1; }
stage 02_data        get_data
[ "$LAST_RC" -eq 0 ] || { echo "Dataset missing; stopping."; exit 1; }
stage 03_infos       make_infos
[ "$LAST_RC" -eq 0 ] || { echo "Info files missing; stopping."; exit 1; }

# The three evaluations are independent: one failing does not stop the others.
stage 10_det_fusion run_eval 10_det_fusion "$CFG_DET"   "$CKPT/bevfusion-det.pth"  bbox
stage 11_seg_fusion run_eval 11_seg_fusion "$CFG_SEG"   "$CKPT/bevfusion-seg.pth"  map
stage 12_det_lidar  run_eval 12_det_lidar  "$CFG_LIDAR" "$CKPT/lidar-only-det.pth" bbox
# Pictures for all 6019 frames would take too long; step 1A already provides them.
if [ "$MODE" = mini ]; then stage 20_viz viz; fi

python /step/summarize.py "$OUT" "$MODE" | tee "$OUT/summary.txt"
chmod -R a+rwX "$OUT" 2>/dev/null
echo
echo "Done. Commit and push the results folder this run wrote."
