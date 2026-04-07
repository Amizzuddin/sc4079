################################################################################
#  Filename:      monitoring_tool/camera_info_relay.py                         #
#  Project:       Web Network Visualizer                                       #
#  Created Date:  Wednesday, March 18th 2026, 5:28:32 pm                       #
#  Author:        Amizzuddin Amin Chan                                         #
#  Description:   <<ADD Description>>                                          #
#  --------------------------------------------------------------------------- #
#  Last Modified: Wednesday March 18th 2026 6:47:13 pm                         #
#  Modified By:   Amizzuddin Amin Chan                                         #
#  --------------------------------------------------------------------------- #
#  HISTORY:                                                                    #
#  Date         By    Comments                                                 #
#  ----------   ---   -------------------------------------------------------- #
################################################################################
"""
camera_info_relay.py (NOTE: Code is taken from amizzudin/realsense)

Relays CameraInfo from a /network topic to a standard topic name
so RViz2 image display plugins can find the camera info.

Parameters
----------
topic_in  : source topic  (default: /camera/color/camera_info/network)
topic_out : output topic  (default: /camera/color/camera_info)
"""
import contextlib
from typing import List, Optional

import rclpy
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo


class CameraInfoRelay(Node):  # type: ignore[misc]
    def __init__(self) -> None:
        super().__init__("camera_info_relay")

        self.declare_parameter(
            "topic_in",
            "/camera/color/camera_info/network",
            ParameterDescriptor(type=ParameterType.PARAMETER_STRING),
        )
        self.declare_parameter(
            "topic_out",
            "/camera/color/camera_info",
            ParameterDescriptor(type=ParameterType.PARAMETER_STRING),
        )

        topic_in = self.get_parameter("topic_in").value
        topic_out = self.get_parameter("topic_out").value

        self._pub = self.create_publisher(CameraInfo, topic_out, qos_profile_sensor_data)
        self._sub = self.create_subscription(
            CameraInfo,
            topic_in,
            lambda msg: self._pub.publish(msg),
            qos_profile_sensor_data,
        )

        self.get_logger().info(f"Relaying CameraInfo: {topic_in} -> {topic_out}")


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = CameraInfoRelay()
    with contextlib.suppress(KeyboardInterrupt):
        rclpy.spin(node)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
