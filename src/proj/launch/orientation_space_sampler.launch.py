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
                executable="orientation_space_sampler_node",
                output="screen",
                parameters=[
                    moveit_config.to_dict(),
                    {"use_sim_time": use_sim_time},
                    {"planning_group": "whole"},
                    {"end_effector_link": "eef"},
                    {"pose_reference_frame": "world"},
                    {"input_topic": "/clicked_point"},
                    {"output_pose_topic": "/collision_free_pose_samples"},
                    {"best_pose_topic": "/best_collision_free_pose"},
                    {"output_marker_topic": "/collision_free_pose_markers"},
                    {"static_tf_child_frame": "best_collision_free_pose"},
                    {"num_azimuth_samples": 24},
                    {"num_elevation_samples": 9},
                    {"num_roll_samples": 12},
                    {"min_elevation_degrees": -80.0},
                    {"max_elevation_degrees": 80.0},
                    {"ik_timeout_seconds": 0.05},
                    {"joint_distance_weight": 1.0},
                    {"orientation_distance_weight": 0.35},
                    {"tool_forward_axis": [1.0, 0.0, 0.0]},
                    {"tool_rpy_offset": [0.0, 0.0, 0.0]},
                    {"marker_length": 0.18},
                    {"marker_radius": 0.012},
                ],
            ),
        ]
    )