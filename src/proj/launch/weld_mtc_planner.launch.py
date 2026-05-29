import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    moveit_config = (
        MoveItConfigsBuilder("gantry_arm", package_name="gantry_arm_moveit_config")
        .planning_pipelines(default_planning_pipeline="ompl", pipelines=["ompl"])
        .moveit_cpp(
            file_path=os.path.join(
                get_package_share_directory("proj"),
                "config",
                "weld_moveit_cpp.yaml",
            )
        )
        .to_moveit_configs()
    )

    ompl_pipeline = {
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": {
            "planning_plugin": "ompl_interface/OMPLPlanner",
            "request_adapters": [
                "default_planning_request_adapters/ResolveConstraintFrames",
                "default_planning_request_adapters/ValidateWorkspaceBounds",
                "default_planning_request_adapters/CheckStartStateBounds",
                "default_planning_request_adapters/CheckStartStateCollision",
            ],
            "response_adapters": [
                "default_planning_response_adapters/AddTimeOptimalParameterization",
                "default_planning_response_adapters/ValidateSolution",
                "default_planning_response_adapters/DisplayMotionPath",
            ],
            "planner_configs": {
                "RRTConnectkConfigDefault": {
                    "type": "geometric::RRTConnect",
                    "range": 0.0,
                },
            },
            "whole": {
                "planner_configs": ["RRTConnectkConfigDefault"],
            },
        },
    }

    use_sim_time = LaunchConfiguration("use_sim_time")
    auto_execute = LaunchConfiguration("auto_execute")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use simulation clock if true",
            ),
            DeclareLaunchArgument(
                "auto_execute",
                default_value="false",
                description="Execute the best planned solution automatically",
            ),
            Node(
                package="proj",
                executable="weld_mtc_planner_node",
                output="screen",
                parameters=[
                    moveit_config.to_dict(),
                    ompl_pipeline,
                    {"use_sim_time": use_sim_time},
                    {"planning_group": "whole"},
                    {"end_effector_link": "eef"},
                    {"pose_reference_frame": "world"},
                    {"target_topic": "/task_waypoints"},
                    {"num_roll_samples": 24},
                    {"num_pitch_samples": 5},
                    {"pitch_range_degrees": 20.0},
                    {"beam_width": 8},
                    {"ik_timeout_seconds": 0.03},
                    {"approach_planning_time": 8.0},
                    {"approach_planning_attempts": 10},
                    {"stage_timeout_seconds": 8.0},
                    {"cartesian_step": 0.003},
                    {"cartesian_min_fraction": 0.995},
                    {"cartesian_rotational_precision": 0.02},
                    {"max_velocity_scale": 0.08},
                    {"max_acceleration_scale": 0.08},
                    {"orientation_reference_axis": [0.0, 0.0, -1.0]},
                    {"tool_rpy_offset": [0.0, 0.0, 0.0]},
                    {"auto_execute": auto_execute},
                ],
            ),
        ]
    )