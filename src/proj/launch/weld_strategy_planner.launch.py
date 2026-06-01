import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    moveit_config = MoveItConfigsBuilder(
        "gantry_arm", package_name="gantry_arm_moveit_config"
    ).to_moveit_configs()

    use_sim_time = LaunchConfiguration("use_sim_time")
    config_path = os.path.join(
        get_package_share_directory("proj"),
        "config",
        "weld_strategy_planner.yaml",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use simulation clock if true",
            ),
            Node(
                package="proj",
                executable="weld_strategy_planner_node",
                output="screen",
                parameters=[
                    moveit_config.to_dict(),
                    config_path,
                    {"use_sim_time": use_sim_time},
                ],
            ),
        ]
    )
