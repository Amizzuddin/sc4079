################################################################################
#  Filename:      launch/action_recognition.launch.py                          #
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
            Node(
                package="action_recognition",
                executable="inference_node",
                name="action_recognition_inference",
                output="screen",
                parameters=[
                    {
                        "checkpoint_path": f"{get_package_share_directory('action_recognition')}/model/NTU.pth",
                        "classes_yaml": (
                            f"{get_package_share_directory('action_recognition')}/config/ntu_rgbd_60_classes.yaml"
                        ),
                        "input_mode": "pointcloud",
                        "pointcloud_topic": "/camera/depth/color/points",
                        "inference_rate": 2.0,
                        "device": "cuda",
                    }
                ],
            ),
        ]
    )
