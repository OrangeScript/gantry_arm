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

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use simulation clock if true",
            ),
            Node(
                package="proj",
                executable="hybrid_waypoint_executor_node",
                output="screen",
                parameters=[
                    moveit_config.to_dict(),
                    {"use_sim_time": use_sim_time},
                    {"planning_group": "whole"},
                    {"end_effector_link": "eef"},
                    {"pose_reference_frame": "world"},
                    {"num_roll_samples": 8},
                    {"stage_timeout_seconds": 4.0},
                    {"cartesian_step": 0.005},
                    {"cartesian_min_fraction": 0.98},
                    {"max_velocity_scale": 0.1},
                    {"max_acceleration_scale": 0.1},
                    {"enable_mtc_preview": False},
                    {"local_reseed_attempts": 6},
                    {"local_reseed_distance": 0.25},
                    {"auto_execute": False},
                    {"output_marker_topic": "/hybrid_waypoint_markers"},
                    {"output_trajectory_topic": "/display_planned_path"},
                ],
            ),
        ]
    )