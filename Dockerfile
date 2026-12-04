# ROS 2 dev container for wrapping BEVFusion.
# Starts from the step 1 NVIDIA image (CUDA 12.8, TensorRT 10.9, CUDA-BEVFusion source
# with the real libspconv) instead of osrf/ros, because the wrapper has to build and
# run against TensorRT. That image is Ubuntu 24.04, the release ROS 2 Jazzy targets,
# so ROS installs from its standard apt repository.
FROM bevfusion-nvidia:step1
SHELL ["/bin/bash", "-c"]

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl gnupg2 && \
    curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
      -o /usr/share/keyrings/ros-archive-keyring.gpg && \
    echo "deb [arch=amd64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu noble main" \
      > /etc/apt/sources.list.d/ros2.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      ros-jazzy-desktop python3-colcon-common-extensions python3-rosdep git vim && \
    rm -rf /var/lib/apt/lists/* && \
    rosdep init

WORKDIR /workspace
RUN echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc
