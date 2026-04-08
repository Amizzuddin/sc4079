import os
from glob import glob

from setuptools import setup

package_name = "action_recognition"

setup(
    name=package_name,
    version="0.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob(os.path.join("launch", "*.py"))),
        (os.path.join("share", package_name, "config"), glob(os.path.join("config", "*.yaml"))),
        (
            os.path.join("share", package_name, "model"),
            glob(os.path.join("model", "*.pth")) + glob(os.path.join("model", "*.pt")),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="AmizzuddinAminChan",
    maintainer_email="amizzuddinamin@outlook.com",
    description="TODO: Package description",
    license="TODO: License declaration",
    entry_points={
        "console_scripts": [
            "image_decompressor = action_recognition.image_decompressor:main",
            "camera_info_relay = action_recognition.camera_info_relay:main",
            "model_training = action_recognition.model_training:main",
            "inference_node = action_recognition.inference_node:main",
            "person_detector = action_recognition.person_detector_node:main",
        ],
    },
)
