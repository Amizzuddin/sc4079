ARG REPOSITORY
ARG ROOT_DIRECTORY=/root
ARG WORKSPACE=${ROOT_DIRECTORY}/${REPOSITORY}
ARG DISTRO=foxy
############################################### BASE IMAGE ###############################################
FROM nvcr.io/nvidia/l4t-jetpack:r35.4.1 AS base

ARG REPOSITORY
ARG ROOT_DIRECTORY
ARG WORKSPACE
ARG DISTRO

SHELL ["/bin/bash", "-c"]

# Environment Setup
ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:$PATH
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:$LD_LIBRARY_PATH
ENV PYTHONPATH=/usr/local/lib/python3.8/dist-packages:${PYTHONPATH}

# INSTALL System Dependencies
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
    --mount=target=/var/cache/apt,type=cache,id=apt \
    apt-get update && apt-get install -y --no-install-recommends \
    wget \
    git \
    python3-pip \
    libopenblas-dev \
    liblapack-dev \
    libomp-dev

# Install PyTorch (NVIDIA's ARM64 wheel for JetPack 5.1.x / L4T 35.4.1)
RUN wget https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl && \
    pip3 install torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl && \
    rm torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl

# Install build-time dependencies explicitly
RUN --mount=type=cache,id=pip,target=/root/.cache/pip \
    pip3 install packaging setuptools wheel numpy==1.23.5

##### causal-conv1d #####
ENV DEPENDENCIES_DIRECTORY=/root/Dependencies
RUN mkdir -p ${DEPENDENCIES_DIRECTORY}
WORKDIR ${DEPENDENCIES_DIRECTORY}

# Clone and Build. NOTE: Force the version that supports Python 3.8
RUN git clone https://github.com/Dao-AILab/causal-conv1d.git && \
    cd causal-conv1d && \
    git checkout v1.1.0

WORKDIR ${DEPENDENCIES_DIRECTORY}/causal-conv1d
RUN --mount=type=cache,id=pip,target=/root/.cache/pip \
    CAUSAL_CONV1D_FORCE_BUILD=TRUE pip3 install . --no-build-isolation

# Copy Workspace into the container
# COPY workspace /root/workspace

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
    ssh \
    git

# Install development python packages
COPY .devcontainer/requirements.txt .
RUN --mount=type=cache,id=pip,target=/root/.cache/${REPOSITORY} \
    python3 -m pip install --upgrade -r requirements.txt

RUN echo alias ll="'ls -alF'" >>  ~/.bashrc

# Add Git autocompletion
RUN echo "source /usr/share/bash-completion/completions/git" >> ~/.bashrc

# Set this for podman devcontainer mounting source code folder from host
# otherwise there is warning dubious ownership
RUN git config --global --add safe.directory "*"
