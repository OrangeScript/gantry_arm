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
                executable="waypoint_orientation_prefilter_node",
                output="screen",
                parameters=[
                    moveit_config.to_dict(),
                    {"use_sim_time": use_sim_time},
                    {"planning_group": "whole"},
                    {"end_effector_link": "eef"},
                    {"target_topic": "/task_waypoints"},
                    {"optimized_topic": "/task_waypoints_optimized"},
                    {"pose_reference_frame": "world"},
                    {"num_roll_samples": 12},
                    {"num_pitch_samples": 3},
                    {"pitch_range_degrees": 15.0},
                    {"max_candidates_per_point": 6},
                    {"ik_timeout_seconds": 0.05},
                    {"ray_max_distance": 0.35},
                    {"ray_origin_offset": 0.01},
                    {"min_ray_clearance": 0.03},
                    {"require_bidirectional_ray_clearance": False},
                    {"min_collision_clearance": 0.005},
                ],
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
                    {"optimized_topic": "/task_waypoints_optimized"},
                    {"pose_reference_frame": "world"},
                    {"stage_timeout_seconds": 6.0},
                    {"cartesian_step": 0.005},
                    {"cartesian_min_fraction": 0.98},
                    {"max_solutions": 1},
                    {"relocation_interval": 6},
                    {"relocation_named_target": "ready"},
                    {"auto_execute": False},
                ],
            ),
        ]
    )