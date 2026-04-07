#!/bin/bash

# --- PreCommit ---
# Run below command to update pre-commit configs, if needed (Note that it will take a while to update)
# pre-commit autoupdate
pre-commit install
pre-commit run --all-files

# Build ROS packages
echo ""
. ${WORKSPACE}/colcon_build.sh
