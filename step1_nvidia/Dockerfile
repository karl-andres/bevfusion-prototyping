# Environment for NVIDIA's CUDA-BEVFusion: BEVFusion detection running on TensorRT.
# This image carries CUDA 12.8.1 and TensorRT 10.9, which matches the x86_64_cuda12.8
# build of NVIDIA's sparse-convolution library shipped in their repository.
FROM nvcr.io/nvidia/tensorrt:25.03-py3

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      git wget unzip ca-certificates build-essential cmake \
      libprotobuf-dev protobuf-compiler && \
    rm -rf /var/lib/apt/lists/*

# Head of NVIDIA-AI-IOT/Lidar_AI_Solution on 2026-12-03 (last change 2026-07-28).
# Only the three small header submodules the build includes are fetched.
ARG LIDAR_AI_COMMIT=7c1623f234d5a9794fd862c9456f68f87ae7b900
RUN git clone https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution.git /opt/lidar_ai && \
    cd /opt/lidar_ai && git checkout "$LIDAR_AI_COMMIT" && \
    git submodule update --init --depth 1 dependencies/stb dependencies/dlpack dependencies/pybind11 && \
    echo "$LIDAR_AI_COMMIT" > COMMIT
WORKDIR /opt/lidar_ai/CUDA-BEVFusion

# The run script lives in the image. sed strips Windows line endings in case git
# checked it out as CRLF.
COPY in_container.sh /step/
RUN sed -i 's/\r$//' /step/*
