from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    moveit_config = MoveItConfigsBuilder("gantry_arm", package_name="gantry_arm_moveit_config").to_moveit_configs()

    use_sim_time = LaunchConfiguration("use_sim_time")
    declare_use_sim_time = DeclareLaunchArgument(
        "use_sim_time",
        default_value="false",
        description="Use simulation clock if true",
    )

    # MoveGroupInterface demo executable
    move_group_demo = Node(
        name="chomp",
        package="proj",
        executable="chomp_global_waypoint_node",
        output="screen",
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            {"use_sim_time": use_sim_time},
            {"planning_group": "whole"},
            {"end_effector_link": "eef"},
            {"planning_pipeline_id": "chomp"},
            {"pose_reference_frame": "world"},
            {"planning_time": 4.0},
            {"num_planning_attempts": 1},
            {"num_roll_samples": 4},
            {"max_segment_planning_seconds": 20.0},
        ],

    )

    return LaunchDescription([declare_use_sim_time, move_group_demo])
