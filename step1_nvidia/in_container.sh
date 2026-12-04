#!/usr/bin/env bash
# Step 1C, NVIDIA CUDA-BEVFusion: build TensorRT engines from NVIDIA's released ONNX
# models and run them on the example frame bundled with their repository.
# Runs INSIDE the bevfusion-nvidia:step1 container (started by run.ps1 or run.sh).
#   /data  persistent: downloaded models and built engines (not committed)
#   /out   results/step1_nvidia in the repo (committed, small files only)
#
# Detection only: NVIDIA's release has no map-segmentation head.

set -u
APP=/opt/lidar_ai/CUDA-BEVFusion
OUT=/out
DATA=/data/nvidia
MODEL_URL=https://nvidia.box.com/shared/static/vc1ezra9kw7gu7wg3v8cwuiqshwr8b39
EXAMPLE_URL=https://nvidia.box.com/shared/static/g8vxxes3xj1288teyo4og87rn99brdf8

# model directory : precision. The first is NVIDIA's default. Each one builds its own
# engines, which takes several minutes.
VARIANTS="${VARIANTS:-resnet50int8:int8 resnet50:fp16 swint:fp16}"

mkdir -p "$OUT" "$DATA"
exec > >(tee "$OUT/run.log") 2>&1
STATUS="$OUT/status.tsv"
printf 'stage\texit_code\tseconds\n' > "$STATUS"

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
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
  echo "container cpu cores: $(nproc)"; free -g | sed -n 1,2p
  nvcc --version | tail -n 2
  echo "TensorRT: ${TRT_VERSION:-unknown} | CUDA: ${CUDA_VERSION:-unknown}"
  echo "trtexec: $(command -v trtexec)"
  echo "NvInfer.h: $(find /usr /opt -name NvInfer.h 2>/dev/null | head -n 1)"
  echo "libnvinfer: $(find /usr /opt -name 'libnvinfer.so*' 2>/dev/null | head -n 1)"
  cmake --version | head -n 1
  protoc --version
  echo "Lidar_AI_Solution commit: $(cat /opt/lidar_ai/COMMIT)"
  ls /opt/lidar_ai/libraries/3DSparseConvolution/libspconv/lib
  file -L /opt/lidar_ai/libraries/3DSparseConvolution/libspconv/lib/x86_64_*/*.so*
}

fetch() {
  if [ ! -s "$1" ]; then wget -nv -O "$1.part" "$2" && mv "$1.part" "$1"; fi
}

get_models() {
  cd "$DATA"
  fetch model.zip "$MODEL_URL"
  fetch nuScenes-example-data.zip "$EXAMPLE_URL"
  ls -l
  sha256sum model.zip nuScenes-example-data.zip
  [ -d model ] || unzip -q -o model.zip
  [ -d example-data ] || unzip -q -o nuScenes-example-data.zip
  ls model example-data
  # The app expects both folders next to it. Engines are built under model/<name>/build,
  # so linking keeps them on the persistent volume between runs.
  ln -sfn "$DATA/model" "$APP/model"
  ln -sfn "$DATA/example-data" "$APP/example-data"
}

# Point NVIDIA's environment script at this container's TensorRT and CUDA, and tell it
# the GPU generation directly. Their own detection loads libcuda.so by a name that is
# not always present inside containers.
configure() {
  cd "$APP"
  local trt_bin trt_inc trt_lib cuda_major spconv sm
  trt_bin="$(dirname "$(command -v trtexec)")"
  trt_inc="$(dirname "$(find /usr /opt -name NvInfer.h 2>/dev/null | head -n 1)")"
  trt_lib="$(dirname "$(find /usr /opt -name 'libnvinfer.so*' 2>/dev/null | head -n 1)")"
  cuda_major="$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')"
  case "$cuda_major" in
    11) spconv=11.4 ;;
    12) spconv=12.8 ;;
    13) spconv=13.0 ;;
    *) echo "No prebuilt libspconv for CUDA major '$cuda_major'"; return 1 ;;
  esac
  sm="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '. \r')"
  if [ -z "$trt_bin" ] || [ -z "$trt_inc" ] || [ -z "$trt_lib" ] || [ -z "$sm" ]; then
    echo "Could not locate TensorRT (bin='$trt_bin' inc='$trt_inc' lib='$trt_lib') or read the GPU generation ('$sm')"
    return 1
  fi

  sed -i \
    -e "s#^export TensorRT_Lib=.*#export TensorRT_Lib=$trt_lib#" \
    -e "s#^export TensorRT_Inc=.*#export TensorRT_Inc=$trt_inc#" \
    -e "s#^export TensorRT_Bin=.*#export TensorRT_Bin=$trt_bin#" \
    -e "s#^export CUDNN_Lib=.*#export CUDNN_Lib=$trt_lib#" \
    -e "s#^export SPCONV_CUDA_VERSION=.*#export SPCONV_CUDA_VERSION=$spconv#" \
    tool/environment.sh
  printf 'cudasm=%s\n' "$sm" > tool/cudasm.sh
  grep -nE "^export (TensorRT_|CUDNN_Lib|SPCONV_CUDA_VERSION)" tool/environment.sh
  echo "GPU compute capability passed to the build: sm_$sm"
  echo "NVIDIA's sparse-convolution README lists sm_80, sm_86 and sm_87 as supported."
}

build_app() {
  cd "$APP"
  set +u  # NVIDIA's environment script reads variables that may be unset
  # Regenerate the ONNX protobuf sources for this container's protobuf version.
  bash src/onnx/make_pb.sh
  # shellcheck disable=SC1091
  . tool/environment.sh
  test "$ConfigurationStatus" = Success
  # The project asks for CMake 2.8 behaviour, which CMake 4 refuses unless told this.
  export CMAKE_POLICY_VERSION_MINIMUM=3.5
  rm -rf build && mkdir -p build && cd build
  cmake ..
  make -j"$(nproc)"
  ls -l bevfusion libbevfusion_core.so
}

run_variant() {  # run_variant <model> <precision>
  cd "$APP"
  # NVIDIA's scripts read the model and precision from tool/environment.sh.
  sed -i \
    -e "s#^export DEBUG_MODEL=.*#export DEBUG_MODEL=$1#" \
    -e "s#^export DEBUG_PRECISION=.*#export DEBUG_PRECISION=$2#" \
    tool/environment.sh

  echo "--- building TensorRT engines for $1 ($2)"
  bash tool/build_trt_engine.sh
  mkdir -p "$OUT/engine_logs/$1"
  cp "model/$1/build/"*.log "$OUT/engine_logs/$1/" 2>/dev/null || true
  for part in camera.backbone camera.vtransform fuser head.bbox; do
    test -s "model/$1/build/$part.plan"
  done
  ls -l "model/$1/build/"*.plan

  echo "--- running inference on the example frame: $1 ($2)"
  set +u  # NVIDIA's environment script reads variables that may be unset
  # shellcheck disable=SC1091
  . tool/environment.sh
  export LD_LIBRARY_PATH="/opt/lidar_ai/libraries/3DSparseConvolution/libspconv/lib/$(uname -m)_cuda$SPCONV_CUDA_VERSION:$LD_LIBRARY_PATH"
  rm -f build/cuda-bevfusion.jpg
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 1; done ) \
    > "/tmp/gpu_mem_$1.txt" 2>/dev/null &
  local sampler=$!
  local rc=0
  ./build/bevfusion example-data "$1" "$2" || rc=$?
  kill "$sampler" 2>/dev/null || true
  echo "peak GPU memory used (MiB): $(sort -n "/tmp/gpu_mem_$1.txt" | tail -n 1)"
  test "$rc" -eq 0
  test -s build/cuda-bevfusion.jpg
  cp build/cuda-bevfusion.jpg "$OUT/cuda-bevfusion-$1-$2.jpg"
}

stage 00_env       env_info
[ "$LAST_RC" -eq 0 ] || { echo "Environment is broken; stopping."; exit 1; }
stage 01_models    get_models
[ "$LAST_RC" -eq 0 ] || { echo "Models missing; stopping."; exit 1; }
stage 02_configure configure
[ "$LAST_RC" -eq 0 ] || { echo "Configuration failed; stopping."; exit 1; }
stage 03_build     build_app
[ "$LAST_RC" -eq 0 ] || { echo "Build failed; stopping."; exit 1; }

# Variants are independent: one failing does not stop the others.
n=10
for v in $VARIANTS; do
  stage "${n}_${v%%:*}_${v##*:}" run_variant "${v%%:*}" "${v##*:}"
  n=$((n + 1))
done

echo
cat "$STATUS"
chmod -R a+rwX "$OUT" 2>/dev/null
echo
echo "Done. Evidence is in results/step1_nvidia/. Commit and push that folder."
