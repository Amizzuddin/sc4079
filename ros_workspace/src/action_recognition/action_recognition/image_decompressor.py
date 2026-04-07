################################################################################
#  Filename:      monitoring_tool/image_decompressor.py                        #
#  Project:       Web Network Visualizer                                       #
#  Created Date:  Wednesday, March 18th 2026, 5:52:19 pm                       #
#  Author:        Amizzuddin Amin Chan                                         #
#  Description:   Decompresses CompressedImage to raw sensor_msgs/Image        #
#  --------------------------------------------------------------------------- #
#  Last Modified: Friday March 20th 2026 7:02:58 am                            #
#  Modified By:   Amizzuddin Amin Chan                                         #
#  --------------------------------------------------------------------------- #
#  HISTORY:                                                                    #
#  Date         By    Comments                                                 #
#  ----------   ---   -------------------------------------------------------- #
#  2026-03-19         Fix depth decompression:                                 #
#                     - Read depth_scale from CompressedImage.format field     #
#                       (set by qos_relay.py) instead of hardcoding /256       #
#                     - Output uint16 millimetres so downstream nodes          #
#                       (action_recognition, RViz2) receive correct metric     #
#                       depth values                                            #
#                     - Fall back gracefully if format field is missing        #
################################################################################
"""
image_decompressor.py (NOTE: Code is taken from amizzudin/realsense)

Decompresses CompressedImage (JPEG) to raw sensor_msgs/Image for RViz2
and downstream AI nodes.

Depth decompression contract
-----------------------------
qos_relay.py sends depth as JPEG 8-bit and encodes the normalisation scale
in the CompressedImage.format field:

    format = "jpeg;depth_scale=<float>"   e.g. "jpeg;depth_scale=40.0"

This node reads that field and inverts the normalisation:

    depth_mm (uint16) = pixel_value (uint8) * depth_scale

producing a correct 16-bit depth image in millimetres, identical to what the
RealSense driver originally published.

Parameters
----------
topic_in        : CompressedImage source topic
topic_out       : raw Image output topic
encoding        : 'bgr8' for color, '16UC1' for depth
depth_scale_fallback : depth_scale to use if not found in format field (default 40.0)
"""
import contextlib
from typing import List, Optional

import cv2
import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image


def _parse_depth_scale(format_str: str, fallback: float) -> float:
    """
    Extract depth_scale from a format string like "jpeg;depth_scale=40.0".
    Returns `fallback` if the field is absent (e.g. plain "jpeg").
    """
    for part in format_str.split(";"):
        part = part.strip()
        if part.startswith("depth_scale="):
            with contextlib.suppress(ValueError):
                return float(part.split("=", 1)[1])
    return fallback


class ImageDecompressor(Node):  # type: ignore[misc]
    """
    Decompresses CompressedImage topics to raw Image topics.

    For depth images the node:
      1. JPEG-decodes the 8-bit array.
      2. Reads depth_scale from the CompressedImage.format field.
      3. Multiplies pixel values by depth_scale to recover uint16 millimetres.
      4. Publishes as encoding='16UC1'.
    """

    def __init__(self) -> None:
        super().__init__("image_decompressor")

        self.declare_parameter(
            "topic_in",
            "/camera/depth/image_rect_raw/compressed/network",
            ParameterDescriptor(type=ParameterType.PARAMETER_STRING),
        )
        self.declare_parameter(
            "topic_out",
            "/camera/depth/image_rect_raw/viz",
            ParameterDescriptor(type=ParameterType.PARAMETER_STRING),
        )
        self.declare_parameter(
            "encoding",
            "bgr8",
            ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="'bgr8' for colour, '16UC1' for depth",
            ),
        )
        self.declare_parameter(
            "depth_scale_fallback",
            40.0,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description=(
                    "depth_scale to use when not present in CompressedImage.format. "
                    "Must match the value used in qos_relay."
                ),
            ),
        )

        topic_in = self.get_parameter("topic_in").value
        topic_out = self.get_parameter("topic_out").value
        self._enc = self.get_parameter("encoding").value
        self._depth_scale_fallback = self.get_parameter("depth_scale_fallback").value

        self._pub = self.create_publisher(Image, topic_out, 10)
        self._sub = self.create_subscription(
            CompressedImage,
            topic_in,
            self._decompress,
            qos_profile_sensor_data,
        )
        self.get_logger().info(
            f"ImageDecompressor ready  |  encoding={self._enc}\n" f"  IN  : {topic_in}\n" f"  OUT : {topic_out}"
        )

    def _decompress(self, msg: CompressedImage) -> None:
        arr = np.frombuffer(msg.data, np.uint8)

        if self._enc == "16UC1":
            self._decompress_depth(msg, arr)
        else:
            self._decompress_color(msg, arr)

    # ── Depth ────────────────────────────────────────────────────────────────

    def _decompress_depth(self, msg: CompressedImage, raw: np.ndarray) -> None:
        """
        Decode JPEG 8-bit depth, invert normalisation → uint16 millimetres.
        """
        # Decode as grayscale (8-bit JPEG)
        img_8 = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
        if img_8 is None:
            self.get_logger().warn("Failed to decode depth JPEG")
            return

        # Read depth_scale from format field (set by qos_relay)
        depth_scale = _parse_depth_scale(msg.format, self._depth_scale_fallback)

        # Invert normalisation: pixel * depth_scale = depth_mm
        depth_mm = (img_8.astype(np.float32) * depth_scale).astype(np.uint16)

        out = Image()
        out.header = msg.header
        out.height = depth_mm.shape[0]
        out.width = depth_mm.shape[1]
        out.encoding = "16UC1"
        out.is_bigendian = False
        out.step = out.width * 2  # uint16 = 2 bytes/pixel
        out.data = depth_mm.tobytes()
        self._pub.publish(out)

    # ── Colour ───────────────────────────────────────────────────────────────

    def _decompress_color(self, msg: CompressedImage, raw: np.ndarray) -> None:
        """Decode JPEG colour → bgr8."""
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)  # BGR
        if img is None:
            self.get_logger().warn("Failed to decode color JPEG")
            return

        out = Image()
        out.header = msg.header
        out.height = img.shape[0]
        out.width = img.shape[1]
        out.encoding = "bgr8"
        out.is_bigendian = False
        out.step = out.width * 3
        out.data = img.tobytes()
        self._pub.publish(out)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = ImageDecompressor()
    with contextlib.suppress(KeyboardInterrupt):
        rclpy.spin(node)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
