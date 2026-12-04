# Environment for the archived MIT BEVFusion code (github.com/mit-han-lab/bevfusion).
# The code needs Python 3.8, PyTorch <= 1.10.2, mmcv 1.4.0 and mmdet 2.20.0, so
# everything is pinned and kept inside this image.
FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

# The image's NVIDIA apt lists are not needed here; dropping them avoids a build
# failure if their signing key is out of date.
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia-ml*.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      python3.8 python3.8-dev python3-pip \
      git wget curl unzip ca-certificates build-essential ninja-build \
      libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender1 \
      openmpi-bin libopenmpi-dev && \
    ln -sf /usr/bin/python3.8 /usr/local/bin/python && \
    rm -rf /var/lib/apt/lists/*

RUN python -m pip install -U "pip<25.1" "setuptools==59.5.0" wheel

RUN pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 \
      -f https://download.pytorch.org/whl/cu113/torch_stable.html

RUN pip install mmcv-full==1.4.0 \
      -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html

# numpy must stay below 1.24: the MIT code still uses np.bool and np.float.
RUN pip install numpy==1.23.5 mmdet==2.20.0 Pillow==8.4.0 numba==0.48.0 \
      mpi4py==3.0.3 yapf==0.40.1 tqdm torchpack nuscenes-devkit

# Last commit before the repository was archived.
ARG BEVFUSION_COMMIT=326653dc06e0938edf1aae7d01efcd158ba83de5
RUN git clone https://github.com/mit-han-lab/bevfusion.git /opt/bevfusion && \
    cd /opt/bevfusion && git checkout "$BEVFUSION_COMMIT" && \
    echo "$BEVFUSION_COMMIT" > COMMIT
WORKDIR /opt/bevfusion

# The released camera+lidar checkpoint stores its depth layer with 1 input channel
# (encoders.camera.vtransform.dtransform.0.weight is 8x1x1x1). At this commit the
# code defaults, added later for radar, feed that layer 6 channels and overwrite the
# height of every lidar point. Turning both defaults off restores the lidar
# behaviour the checkpoint was trained with (upstream issue #478).
RUN sed -i 's/height_expand=True,/height_expand=False,/; s/add_depth_features=True,/add_depth_features=False,/' \
      mmdet3d/models/vtransforms/base.py && \
    test "$(grep -cE '^\s+(height_expand|add_depth_features)=False,' mmdet3d/models/vtransforms/base.py)" = 2

# No GPU is visible during `docker build`, so the build is told to compile the CUDA
# code anyway and for which GPU generations: GTX 10, RTX 20 / T4, A100, RTX 30.
# RTX 40 cards are expected to run the RTX 30 build; that is not yet tested.
# RTX 50 cards are too new for PyTorch 1.10 and need a different route.
ENV FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="6.1;7.5;8.0;8.6"
RUN python setup.py develop

# Fails the build early if the Python stack does not import. The compiled CUDA
# code is checked at run time in stage 00_env, where a GPU is present.
RUN python -c "import numpy, numba, mmcv, mmdet, torchpack, nuscenes; print('imports ok')"

# Applied after the compile on purpose: it changes Python source only, so the slow
# compile layer above stays cached.
COPY patch_feature_decorator.py /tmp/patch_feature_decorator.py
RUN python /tmp/patch_feature_decorator.py /opt/bevfusion

# The run scripts live in the image, so nothing depends on how the host mounts or
# line-ends them. sed strips Windows line endings in case git checked them out as CRLF.
COPY *.sh *.py /step/
RUN sed -i 's/\r$//' /step/*
