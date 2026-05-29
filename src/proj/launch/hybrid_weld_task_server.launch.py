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
                executable="hybrid_weld_task_server_node",
                output="screen",
                parameters=[
                    moveit_config.to_dict(),
                    {"use_sim_time": use_sim_time},
                    {"planning_group": "whole"},
                    {"end_effector_link": "eef"},
                    {"pose_reference_frame": "world"},
                    {"action_name": "execute_hybrid_weld_task"},
                    {"cartesian_step": 0.005},
                    {"beam_width": 8},
                    {"roll_samples": 16},
                    {"approach_roll_samples": 8},
                    {"approach_beam_width": 3},
                    {"approach_nullspace_samples": 4},
                    {"corner_roll_samples": 8},
                    {"corner_orientation_steps": 4},
                    {"corner_nullspace_samples_per_step": 3},
                    {"corner_beam_width": 4},
                    {"nullspace_samples_per_step": 6},
                    {"nullspace_samples_at_start": 32},
                    {"local_reseed_distance": 0.18},
                    {"start_reseed_distance": 1.0},
                    {"transition_reseed_distance": 0.45},
                    {"ik_timeout_seconds": 0.035},
                    {"approach_planning_time": 4.0},
                    {"transition_planning_time": 2.0},
                    {"max_free_plan_candidates": 96},
                    {"max_joint_step": 0.75},
                    {"max_corner_joint_step": 1.20},
                    {"min_solution_distance": 0.03},
                    {"weld_point_duration": 0.05},
                    {"joint_distance_weight": 1.0},
                    {"gantry_motion_weight": 0.35},
                    {"joint_limit_weight": 0.05},
                    {"roll_distance_weight": 0.2},
                    {"free_plan_weight": 0.2},
                    {"pose_goal_tolerance": 0.01},
                    {"orientation_goal_tolerance": 0.08},
                    {"tf_timeout_seconds": 0.25},
                    {"enable_fast_pose_approach": True},
                    {"enable_in_place_corner_transition": True},
                    {"orientation_reference_axis": [0.0, 0.0, -1.0]},
                    {"tool_rpy_offset": [0.0, 0.0, 0.0]},
                    {"output_trajectory_topic": "/display_planned_path"},
                    {"output_marker_topic": "/hybrid_weld_markers"},
                ],
            ),
        ]
    )
