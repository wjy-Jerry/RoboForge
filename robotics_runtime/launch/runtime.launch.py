import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("model", description="Path to exported waypoint-7 ONNX"),
        DeclareLaunchArgument("camera_execution", default_value="worker", choices=["inline", "worker"]),
        ExecuteProcess(cmd=[sys.executable, "-m", "roboforge.ros_sim"], output="screen",
                       additional_env={"ROBOFORGE_CAMERA": LaunchConfiguration("camera_execution")}),
        Node(package="roboforge_runtime", executable="policy_node",
             parameters=[{"model": LaunchConfiguration("model")}], output="screen"),
    ])
