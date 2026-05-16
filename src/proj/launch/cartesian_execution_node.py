from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    moveit_config = MoveItConfigsBuilder("gantry_ur_robot", package_name="gantry_arm_moveit_config").to_moveit_configs()

    # MoveGroupInterface demo executable
    move_group_demo = Node(
        name="cartesian_node",
        package="proj",
        executable="cartesian_node",
        output="screen",
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            {"use_sim_time": True},
            {"planning_group": "whole"},
            {"end_effector_link": "eef"},
        ],

    )

    return LaunchDescription([move_group_demo])
