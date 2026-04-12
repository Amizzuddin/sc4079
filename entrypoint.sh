#!/bin/bash
set -e

echo "ROS_DISTRO: ${ROS_DISTRO}"
# Source the ROS 2 installation
. /opt/ros/$ROS_DISTRO/setup.bash
. $WORKSPACE/ros_workspace/install/setup.bash

# Execute the command passed to the container
exec "$@"
