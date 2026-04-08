################################################################################
#  Filename:      launch/person_detection.launch.py                            #
#  Project:       sc4079                                                       #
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

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            # ── Person detection + inference pipeline ────────────────────
            # person_detector runs YOLOv8 on x86_64 (RGB + depth → 3D bbox).
            # inference_node runs UST-SSM (can run on Xavier or x86_64).
            Node(
                package="action_recognition",
                executable="person_detector",
                name="person_detector",
                output="screen",
                arguments=[
                    "--rgb_topic",
                    "/camera/color/image_raw",
                    "--depth_topic",
                    "/camera/depth/image_rect",
                    "--detection_rate",
                    "5.0",
                    "--yolo_model",
                    f"{get_package_share_directory('action_recognition')}/model/yolov8n.pt",
                    "--yolo_confidence",
                    "0.5",
                    "--yolo_device",
                    "cpu",
                ],
            ),
        ]
    )
