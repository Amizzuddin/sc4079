ARG BASE_IMAGE
ARG REPOSITORY
ARG ROOT_DIRECTORY=/root
ARG WORKSPACE=${ROOT_DIRECTORY}/${REPOSITORY}
ARG ROS_DISTRO=foxy
ARG ARCHITECTURE
ARG CUDA_ARCH
################################################ BASE IMAGE ################################################
FROM ${BASE_IMAGE} AS base

ARG REPOSITORY
ARG ROOT_DIRECTORY
ARG WORKSPACE
ARG ROS_DISTRO
ARG ARCHITECTURE
ARG CUDA_ARCH

# Environment Setup
ENV WORKSPACE=${WORKSPACE}
ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:$PATH
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:$LD_LIBRARY_PATH
ENV PYTHONPATH=/usr/local/lib/python3.8/dist-packages:${PYTHONPATH}
ENV ROS_DISTRO=${ROS_DISTRO}

SHELL ["/bin/bash", "-c"]

WORKDIR ${ROOT_DIRECTORY}

# INSTALL System Dependencies
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
    --mount=target=/var/cache/apt,type=cache,id=apt \
    apt-get update && apt-get install -y --no-install-recommends \
    wget \
    git \
    python3-dev \
    python3-pip \
    libopenblas-dev \
    liblapack-dev \
    libomp-dev \
    curl \
    gnupg2 \
    lsb-release

# Install PyTorch version 2.0.0
RUN if [ "$ARCHITECTURE" = "AGX_XAVIER" ]; then \
        # Install PyTorch (NVIDIA's ARM64 wheel for JetPack 5.1.x / L4T 35.4.1)
        wget https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl && \
        pip3 install torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl && \
        rm torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl; \
    else \
        pip3 install "typing-extensions==4.5.0" && \
        pip3 install torch==2.0.0 --index-url https://download.pytorch.org/whl/cu118; \
    fi

# Install build-time dependencies explicitly
RUN --mount=type=cache,id=pip,target=/root/.cache/pip \
    pip3 install packaging setuptools wheel numpy==1.23.5

ENV DEPENDENCIES_DIRECTORY=/root/Dependencies
RUN mkdir -p ${DEPENDENCIES_DIRECTORY}

##### causal-conv1d #####
# causal-conv1d v1.1.0 (last version supporting Python 3.8)
WORKDIR ${DEPENDENCIES_DIRECTORY}
# Clone and Build. NOTE: Force the version that supports Python 3.8
RUN git clone https://github.com/Dao-AILab/causal-conv1d.git && \
    cd causal-conv1d && \
    git checkout v1.1.0 && \
    # Delete version check that's blocking "only supported on CUDA 11.6 and above"
    sed -i 's/if bare_metal_version < Version("11.6"):/if False:/' setup.py

# Build with Compute Capability 7.2 (AGX Xavier)
WORKDIR ${DEPENDENCIES_DIRECTORY}/causal-conv1d
RUN ls -l /usr/local/cuda/include/cuda.h && nvcc --version
RUN --mount=type=cache,id=pip,target=/root/.cache/pip \
    TORCH_CUDA_ARCH_LIST=${CUDA_ARCH} \
    CAUSAL_CONV1D_FORCE_BUILD=TRUE \
    MAX_JOBS=1 \
    pip3 install . --no-build-isolation

##### mamba-ssm #####
# mamba-ssm v1.1.1
WORKDIR ${DEPENDENCIES_DIRECTORY}
RUN git clone https://github.com/state-spaces/mamba.git && \
    cd mamba && \
    git checkout v1.1.1 && \
    # Delete version check that's blocking "only supported on CUDA 11.6 and above"
    sed -i 's/if bare_metal_version[[:space:]]*<[[:space:]]*Version("11.6"):/if False:/' setup.py && \
    # Remove triton from requirements list by finds triton line and deletes it entirely, handle syntax safely
    sed -i "/'triton',/d" setup.py && \
    sed -i '/"triton",/d' setup.py && \
    sed -i "s/'triton'//" setup.py && \
    sed -i 's/"triton"//' setup.py

# Install build-time dependencies without triggering build-isolation bugs
RUN --mount=type=cache,id=pip,target=/root/.cache/pip \
    python3 -m pip install --upgrade pip && \
    # Install tokenizers FIRST using a binary wheel to avoid build-from-source bug
    python3 -m pip install --only-binary=:all: "tokenizers==0.15.2" && \
    python3 -m pip install maturin "setuptools-scm<7" && \
    python3 -m pip install "transformers==4.38.2"

WORKDIR ${DEPENDENCIES_DIRECTORY}/mamba
RUN --mount=type=cache,id=pip,target=/root/.cache/pip \
    TORCH_CUDA_ARCH_LIST=${CUDA_ARCH} \
    MAX_JOBS=1 \
    pip3 install . --no-build-isolation

# Add ROS2 apt repository
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg && \
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
        http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" \
        > /etc/apt/sources.list.d/ros2.list

# Install ROS2 base + rviz2
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
    --mount=target=/var/cache/apt,type=cache,id=apt \
    apt-get update && apt-get install -y --no-install-recommends \
    ros-${ROS_DISTRO}-ros-base \
    ros-${ROS_DISTRO}-rviz2 \
    ros-${ROS_DISTRO}-rqt* \
    ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
    ros-${ROS_DISTRO}-image-transport-plugins \
    python3-colcon-common-extensions \
    python3-rosdep \
    libqt5svg5 \
    # ── Python packages bound to the system OpenCV / ROS2 ABI ──────────────── #
    # opencv-python-headless must NOT be installed via pip:
    #   (1) cv_bridge links against system libopencv at the C++ level —
    #       a pip wheel mismatch causes ABI conflicts / silent data corruption.
    #   (2) On AGX Xavier the base image ships CUDA-accelerated OpenCV via apt;
    #       pip opencv-python-headless is CPU-only and would shadow it.
    python3-opencv

# Source the ROS distro
RUN echo "source /opt/ros/$ROS_DISTRO/setup.bash" >> ${ROOT_DIRECTORY}/.bashrc
RUN echo "source /usr/share/colcon_argcomplete/hook/colcon-argcomplete.bash" >> ${ROOT_DIRECTORY}/.bashrc
RUN echo "source /usr/share/colcon_cd/function/colcon_cd.sh" >> ${ROOT_DIRECTORY}/.bashrc
RUN echo "export _colcon_cd_root=/opt/ros/$ROS_DISTRO/" >> ${ROOT_DIRECTORY}/.bashrc

# Install python packages
COPY requirements.txt .
COPY constraints.txt .
RUN --mount=type=cache,id=pip,target=/root/.cache/${REPOSITORY} \
    python3 -m pip install --upgrade --ignore-installed -c constraints.txt -r requirements.txt

WORKDIR ${WORKSPACE}

################################################ BASE PRODUCTION IMAGE ################################################
FROM base AS prod
ARG REPOSITORY
ARG ROOT_DIRECTORY
ARG WORKSPACE
ARG DISTRO

ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ENV CYCLONEDDS_URI="file:///${WORKSPACE}/dds_config.xml"

# Copy and build custom ROS packages
COPY ros_workspace ${WORKSPACE}/ros_workspace
COPY scripts ${WORKSPACE}/scripts
COPY entrypoint.sh ${WORKSPACE}/entrypoint.sh
COPY dds_config.xml ${WORKSPACE}/dds_config.xml
COPY colcon_build.sh colcon_build.sh

RUN . /opt/ros/${ROS_DISTRO}/setup.bash && ./colcon_build.sh

# To automatically source ROS and colcon in new bash terminal
RUN echo "source ${WORKSPACE}/ros_workspace/install/setup.bash" >> ${ROOT_DIRECTORY}/.bashrc

# Add the build and remove source files (NOTE: ENV values doesnt seems to work)
ENTRYPOINT ["/root/sc4079/entrypoint.sh"]

CMD ["/bin/bash"]

################################################ BASE DEVELOPMENT IMAGE ################################################
FROM base AS dev
ARG REPOSITORY
ARG ROOT_DIRECTORY
ARG WORKSPACE

# additional thing needed but should not be in production
RUN --mount=target=/var/lib/apt/lists,type=cache,id=apt \
    --mount=target=/var/cache/apt,type=cache,id=apt \
    apt-get update && apt-get install -y --no-install-recommends \
    ssh \
    git \
    docker.io

# Install development python packages
COPY .devcontainer/requirements.txt .
RUN --mount=type=cache,id=pip,target=/root/.cache/${REPOSITORY} \
    python3 -m pip install --upgrade -r requirements.txt

RUN echo alias ll="'ls -alF'" >> ${ROOT_DIRECTORY}/.bashrc

# Add Git autocompletion
RUN echo "source /usr/share/bash-completion/completions/git" >> ${ROOT_DIRECTORY}/.bashrc

# Set this for devcontainer mounting source code folder from host
# otherwise there is warning dubious ownership
RUN git config --global --add safe.directory "*"
