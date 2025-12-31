ARG REPOSITORY
ARG ROOT_DIRECTORY=/root
ARG WORKSPACE=${ROOT_DIRECTORY}/${REPOSITORY}
ARG DISTRO=humble
############################################### BASE IMAGE ###############################################
# FROM althack/ros2:humble-cuda-full AS base
# FROM althack/ros2:jazzy-cuda-base AS base
# FROM rwthika/ros2-cuda:jazzy-ros-base AS base
# FROM nvidia/cuda:13.1.0-devel-ubuntu24.04 AS base
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04 AS base

ARG REPOSITORY
ARG ROOT_DIRECTORY
ARG WORKSPACE
ARG DISTRO

ENV CUDA_HOME=/usr/local/cuda

SHELL ["/bin/bash", "-c"]

# UPDATE and UPGRADE related
# using RUN cache to speed up and prevent fetch all of your packages from the internet each time
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
    --mount=target=/var/cache/apt,type=cache,id=apt \
    apt-get update

# APT PACKAGES related
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
    --mount=target=/var/cache/apt,type=cache,id=apt \
    apt-get update && apt-get install -y --no-install-recommends \
    wget \
    git \
    python3-dev \
    python3-pip \
    python3-venv

# RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
#     --mount=target=/var/cache/apt,type=cache,id=apt \
#     apt-get update && apt-get install -y --no-install-recommends \
#     locales \
#     gnupg2 \
#     lsb-release \
#     curl \
#     wget \
#     build-essential \
#     && \
#     rm -rf /var/lib/apt/lists/*

# Create a venv
RUN python3 -m venv /opt/venv

# Activate venv for all future commands
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt ./
RUN --mount=type=cache,id=pip,target=/root/.cache/${REPOSITORY} \
    python3 -m pip install --upgrade -r requirements.txt

COPY external/UST-SSM/requirements.txt ./external/UST-SSM/
RUN --mount=type=cache,id=pip,target=/root/.cache/${REPOSITORY} \
    python3 -m pip install --upgrade -r external/UST-SSM/requirements.txt

# START ROS2 installation

# # Setup environment
# ENV LANG C.UTF-8
# ENV LC_ALL C.UTF-8

## Ensure apt uses the default answers
# ENV DEBIAN_FRONTEND noninteractive

# ## Setup environment
# ENV LANG C.UTF-8
# ENV LC_ALL C.UTF-8

# ## APT PACKAGES related
# RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
#     --mount=target=/var/cache/apt,type=cache,id=apt \
#     apt-get install -y --no-install-recommends \
#     software-properties-common \
#     curl

# RUN add-apt-repository universe

ENV DEBIAN_FRONTEND=noninteractive

# ---------------------------
# 1. Basic dependencies
# ---------------------------
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
    --mount=target=/var/cache/apt,type=cache,id=apt \
    apt-get update && apt-get install -y --no-install-recommends \
    locales \
    gnupg2 \
    lsb-release \
    curl \
    wget \
    build-essential \
    && \
    rm -rf /var/lib/apt/lists/*

# Setup locale
RUN locale-gen en_US en_US.UTF-8
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8

# ---------------------------
# 2. Add ROS 2 apt repository
# ---------------------------
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key | apt-key add -
RUN sh -c 'echo "deb [arch=$(dpkg --print-architecture)] http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" > /etc/apt/sources.list.d/ros2.list'

# ---------------------------
# 3. Install ROS 2 Jazzy + rviz2
# ---------------------------
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
    --mount=target=/var/cache/apt,type=cache,id=apt \
    apt-get update && apt-get install -y --no-install-recommends \
    ros-${DISTRO}-ros-base \
    ros-${DISTRO}-rviz2 \
    ros-${DISTRO}-rviz-common \
    ros-${DISTRO}-rviz-rendering \
    ros-${DISTRO}-desktop  \
    && rm -rf /var/lib/apt/lists/*

# Source ROS always
RUN echo "source /opt/ros/${DISTRO}/setup.bash" >> /etc/bash.bashrc
ENV ROS_DISTRO=${DISTRO}
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=all

# END ROS2 installation

# Copy Workspace into the container
# COPY workspace /root/workspace

# Add Git autocompletion
RUN echo "source /usr/share/bash-completion/completions/git" >> ~/.bashrc

############################################### PRODUCTION IMAGE ###############################################
FROM base AS prod
ARG REPOSITORY
ARG ROOT_DIRECTORY
ARG WORKSPACE
ARG DISTRO

# Add source files
COPY external/ external

# Setup For deployment

############################################### DEVELOPMENT IMAGE ###############################################
FROM base AS dev
ARG REPOSITORY
ARG ROOT_DIRECTORY
ARG WORKSPACE
ARG DISTRO

# additional thing needed but should not be in production
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
    --mount=target=/var/cache/apt,type=cache,id=apt \
    apt-get update && apt-get install -y --no-install-recommends \
    ssh

RUN echo alias ll="'ls -alF'" >>  ~/.bashrc

# Install development python packages
COPY .devcontainer/requirements.txt .
RUN --mount=type=cache,id=pip,target=/root/.cache/${REPOSITORY} \
    python3 -m pip install --upgrade -r requirements.txt

# Set this for podman devcontainer mounting source code folder from host
# otherwise there is warning dubious ownership
RUN git config --global --add safe.directory "*"
