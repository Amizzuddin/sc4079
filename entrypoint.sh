#!/bin/bash
set -e

# Source the ROS 2 installation
. /opt/ros/$ROS_DISTRO/setup.bash
. $WORKSPACE/ros_workspace/install/setup.bash

# Execute the command passed to the container
exec "$@"
