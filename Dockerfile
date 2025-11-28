ARG REPOSITORY
ARG ROOT_DIRECTORY=/root
ARG WORKSPACE=${ROOT_DIRECTORY}/${REPOSITORY}
ARG DISTRO=humble
############################################### BASE IMAGE ###############################################
# FROM althack/ros2:humble-cuda-full AS base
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
    apt-get install -y --no-install-recommends \
    wget \
    git \
    python3-dev \
    python3-pip

COPY requirements.txt ./
RUN --mount=type=cache,id=pip,target=/root/.cache/${REPOSITORY} \
    python3 -m pip install --upgrade -r requirements.txt

COPY external/UST-SSM/requirements.txt ./external/UST-SSM/
RUN --mount=type=cache,id=pip,target=/root/.cache/${REPOSITORY} \
    python3 -m pip install --upgrade -r external/UST-SSM/requirements.txt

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
    apt-get install -y --no-install-recommends \
    ssh

# Install development python packages
COPY .devcontainer/requirements.txt .
RUN --mount=type=cache,id=pip,target=/root/.cache/${REPOSITORY} \
    python3 -m pip install --upgrade -r requirements.txt

# Set this for podman devcontainer mounting source code folder from host
# otherwise there is warning dubious ownership
RUN git config --global --add safe.directory "*"
