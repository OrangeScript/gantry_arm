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
                executable="mtc_linear_waypoint_node",
                output="screen",
                parameters=[
                    moveit_config.to_dict(),
                    {"use_sim_time": use_sim_time},
                    {"planning_group": "whole"},
                    {"end_effector_link": "eef"},
                    {"pose_reference_frame": "world"},
                    {"num_roll_samples": 12},
                    {"num_pitch_samples": 3},
                    {"pitch_range_degrees": 15.0},
                    {"stage_timeout_seconds": 6.0},
                    {"cartesian_step": 0.005},
                    {"cartesian_min_fraction": 0.98},
                    {"max_solutions": 1},
                    {"enable_local_reseed": True},
                    {"local_reseed_max_ik_solutions": 4},
                    {"local_reseed_min_solution_distance": 0.1},
                    {"auto_execute": False},
                ],
            ),
        ]
    )