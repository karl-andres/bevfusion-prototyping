# Environment for NVIDIA's CUDA-BEVFusion: BEVFusion detection running on TensorRT.
# This image carries CUDA 12.8.1 and TensorRT 10.9, which matches the x86_64_cuda12.8
# build of NVIDIA's sparse-convolution library shipped in their repository.
FROM nvcr.io/nvidia/tensorrt:25.03-py3

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      git git-lfs wget unzip ca-certificates build-essential cmake \
      libprotobuf-dev protobuf-compiler file && \
    rm -rf /var/lib/apt/lists/*

# Head of NVIDIA-AI-IOT/Lidar_AI_Solution on 2026-12-03 (last change 2026-07-28).
# Only the three small header submodules the build includes are fetched.
# The prebuilt libspconv.so files are stored in Git LFS: a plain clone leaves
# ~130-byte pointer text files in their place, which the linker then rejects
# ("file format not recognized; treating as linker script"). The clone skips LFS,
# then only the x86_64 libspconv binaries are pulled, and the build stops here if
# any of them is still not a real ELF library.
ARG LIDAR_AI_COMMIT=7c1623f234d5a9794fd862c9456f68f87ae7b900
RUN git lfs install --skip-smudge && \
    git clone https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution.git /opt/lidar_ai && \
    cd /opt/lidar_ai && git checkout "$LIDAR_AI_COMMIT" && \
    git lfs pull --include "libraries/3DSparseConvolution/libspconv/lib/x86_64_*/*" && \
    git submodule update --init --depth 1 dependencies/stb dependencies/dlpack dependencies/pybind11 && \
    for so in libraries/3DSparseConvolution/libspconv/lib/x86_64_*/*.so*; do \
      file -L "$so" | grep -q ELF || { echo "Not an ELF library (LFS pointer?): $so"; head -c 200 "$so"; exit 1; }; \
    done && \
    echo "$LIDAR_AI_COMMIT" > COMMIT
WORKDIR /opt/lidar_ai/CUDA-BEVFusion

# The run script lives in the image. sed strips Windows line endings in case git
# checked it out as CRLF.
COPY in_container.sh /step/
RUN sed -i 's/\r$//' /step/*
