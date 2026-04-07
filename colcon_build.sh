#!/bin/bash

# ADD dependency scripts
. scripts/script_log_color.sh

CURRENT_WORKING_DIR=$(pwd)
ROS_WORKSPACE="${WORKSPACE}/ros_workspace"
cd $ROS_WORKSPACE

echo -e "${CYAN}Build ROS packages...${NO_COLOR}"
colcon build \
    --symlink-install \
    --continue-on-error \
    && echo -e "${GREEN}Build Completed Successfully!${NO_COLOR}"


CUSTOM_ROS_INSTALL_DIR="$ROS_WORKSPACE/install"
if [ -d "$CUSTOM_ROS_INSTALL_DIR" ]; then
    . $ROS_WORKSPACE/install/setup.bash

    BASHRC_FILE="$HOME/.bashrc"
    SOURCE_CUSTOM_ROS_COMMAND="source $ROS_WORKSPACE/install/setup.bash"
    # Check if the 'SOURCE_CUSTOM_ROS_COMMAND' line exists in 'BASHRC_FILE'
    if ! grep -Fxq "$SOURCE_CUSTOM_ROS_COMMAND" "$BASHRC_FILE"; then
        echo "$SOURCE_CUSTOM_ROS_COMMAND" >> "$BASHRC_FILE"
    fi
fi

cd ${CURRENT_WORKING_DIR}
