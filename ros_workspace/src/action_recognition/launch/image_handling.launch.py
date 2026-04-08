################################################################################
#  Filename:      launch/image_decompressor.launch.py                          #
#  Project:       Web Network Visualizer                                       #
#  Created Date:  Wednesday, March 18th 2026, 3:04:46 pm                       #
#  Author:        Amizzuddin Amin Chan                                         #
#  Description:   <<ADD Description>>                                          #
#  --------------------------------------------------------------------------- #
#  Last Modified: Friday March 20th 2026 6:49:45 am                            #
#  Modified By:   Amizzuddin Amin Chan                                         #
#  --------------------------------------------------------------------------- #
#  HISTORY:                                                                    #
#  Date         By    Comments                                                 #
#  ----------   ---   -------------------------------------------------------- #
################################################################################

"""
image_decompressor.launch.py

Usage:
    ros2 launch action_recognition image_decompressor.launch.py

RViz2 topics (after launch):
    /camera/color/image_raw/viz       <- decompressed color for display
    /camera/depth/image_rect_raw/viz  <- decompressed depth for display
    /camera/color/camera_info         <- camera info for image display plugin
    /camera/depth/camera_info         <- camera info for depth display plugin
"""

from launch import LaunchDescription
from launch_ros.actions import Node

DEFAULT_TOPICS = (
    "/camera/color/image_raw/compressed/network,"
    "/camera/depth/image_rect_raw/compressed/network,"
    "/camera/color/camera_info/network,"
    "/camera/depth/camera_info/network"
)


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            # Decompress color -> /camera/color/image_raw/viz
            Node(
                package="action_recognition",
                executable="image_decompressor",
                name="decompress_color",
                output="screen",
                parameters=[
                    {
                        "topic_in": "/camera/color/image_raw/compressed/network",
                        "topic_out": "/camera/color/image_raw/viz",
                        "encoding": "bgr8",
                    }
                ],
            ),
            # Decompress depth -> /camera/depth/image_rect_raw/viz
            Node(
                package="action_recognition",
                executable="image_decompressor",
                name="decompress_depth",
                output="screen",
                parameters=[
                    {
                        "topic_in": "/camera/depth/image_rect_raw/compressed/network",
                        "topic_out": "/camera/depth/image_rect_raw/viz",
                        "encoding": "16UC1",
                    }
                ],
            ),
            # Relay color camera_info -> standard topic name
            Node(
                package="action_recognition",
                executable="camera_info_relay",
                name="relay_color_camera_info",
                output="screen",
                parameters=[
                    {
                        "topic_in": "/camera/color/camera_info/network",
                        "topic_out": "/camera/color/image_raw/camera_info",
                    }
                ],
            ),
            # Relay depth camera_info -> standard topic name
            Node(
                package="action_recognition",
                executable="camera_info_relay",
                name="relay_depth_camera_info",
                output="screen",
                parameters=[
                    {
                        "topic_in": "/camera/depth/camera_info/network",
                        "topic_out": "/camera/depth/image_rect_raw/camera_info",
                    }
                ],
            ),
            # Action recognition inference (requires checkpoint_path)
            # Uncomment and set checkpoint_path to enable live inference:
            # Node(
            #     package="action_recognition",
            #     executable="inference_node",
            #     name="action_recognition_inference",
            #     output="screen",
            #     parameters=[
            #         {
            #             "checkpoint_path": "./checkpoints/best.pth",
            #             "depth_topic": "/camera/depth/image_rect_raw/viz",
            #             "confidence_threshold": 0.3,
            #             "inference_rate": 2.0,
            #             "device": "cuda",
            #         }
            #     ],
            # ),
            # ── Person detection + inference pipeline ────────────────────
            # Uncomment to enable person-gated action recognition.
            # person_detector runs YOLOv8 on x86_64 (RGB + depth → 3D bbox).
            # inference_node runs UST-SSM (can run on Xavier or x86_64).
            # Node(
            #     package="action_recognition",
            #     executable="person_detector",
            #     name="person_detector",
            #     output="screen",
            #     parameters=[
            #         {
            #             "rgb_topic": "/camera/color/image_raw/viz",
            #             "depth_topic": "/camera/depth/image_rect_raw/viz",
            #             "detection_rate": 5.0,
            #             "yolo_model": "yolov8n.pt",
            #             "yolo_confidence": 0.5,
            #             "yolo_device": "cpu",
            #         }
            #     ],
            # ),
            # Node(
            #     package="action_recognition",
            #     executable="inference_node",
            #     name="action_recognition_inference",
            #     output="screen",
            #     parameters=[
            #         {
            #             "checkpoint_path": "./checkpoints/best.pth",
            #             "input_mode": "pointcloud",
            #             "pointcloud_topic": "/camera/depth/color/points",
            #             "inference_rate": 2.0,
            #             "device": "cuda",
            #         }
            #     ],
            # ),
        ]
    )
