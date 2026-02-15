ARG REPOSITORY
ARG ROOT_DIRECTORY=/root
ARG WORKSPACE=${ROOT_DIRECTORY}/${REPOSITORY}
ARG DISTRO=foxy
############################################### BASE IMAGE ###############################################
FROM mambaorg/micromamba:latest AS micromamba-source
FROM nvcr.io/nvidia/l4t-jetpack:r35.4.1 AS base

ARG REPOSITORY
ARG ROOT_DIRECTORY
ARG WORKSPACE
ARG DISTRO

SHELL ["/bin/bash", "-c"]

# Environment Setup
ENV DEBIAN_FRONTEND=noninteractive
ENV MAMBA_ROOT_PREFIX="/opt/conda"
ENV MAMBA_EXE="/bin/micromamba"
ENV PATH="${MAMBA_ROOT_PREFIX}/bin:${PATH}"

# Copy micromamba binary from the source stage
COPY --from=micromamba-source /bin/micromamba /bin/micromamba

# INSTALL System Dependencies
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
    --mount=target=/var/cache/apt,type=cache,id=apt \
    apt-get update && apt-get install -y --no-install-recommends \
    wget

# Initialize micromamba
RUN micromamba shell init -s bash -r $MAMBA_ROOT_PREFIX

# Create 'base' environment. NOTE: creates new environment in $MAMBA_ROOT_PREFIX/envs/<environment_name>
# RUN micromamba create -n base python=3.8 -c conda-forge -y && \
#     micromamba clean --all --yes

# 'Base' environment Installation
RUN micromamba install -y -n base -r $MAMBA_ROOT_PREFIX -c conda-forge \
    python=3.8 \
    pip \
    && micromamba clean --all --yes

# Ensure shell sources mamba config
RUN echo "micromamba activate base" >> ~/.bashrc

# Copy Workspace into the container
# COPY workspace /root/workspace

# Activate 'base' environment by default
# ENTRYPOINT ["/bin/micromamba", "run", "-n", "base"]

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
