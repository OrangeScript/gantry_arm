#include <rclcpp/rclcpp.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <geometry_msgs/msg/pose.hpp>

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("linear_motion_node", rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true));

  // 1. 初始化 MoveGroupInterface（替换 "manipulator" 为你实际的规划组名称）
  moveit::planning_interface::MoveGroupInterface move_group(node, "whole");

  // 2. 关键配置：指定使用 Pilz 规划器和 PTP（点到点）算法
  move_group.setPlanningPipelineId("ompl");
  move_group.setPlannerId("PRMkConfigDefault"); 

  // 3. 设置目标位姿 (Target Pose) —— 这里已经替换为截图中的数据
  geometry_msgs::msg::Pose target_pose;
  
  // 填入截图中的 Orientation (四元数)
  target_pose.orientation.x = 0.827044;
  target_pose.orientation.y = -0.439904;
  target_pose.orientation.z = -0.164002;
  target_pose.orientation.w = 0.309171;

  // 填入截图中的 Position (位置)
  target_pose.position.x = -0.179394;    
  target_pose.position.y = 3.45566;    
  target_pose.position.z = 1.50475;    
  
  move_group.setPoseTarget(target_pose);

  // 4. 可选：设置运动速度和加速度的缩放比例 (0.0 到 1.0 之间)
  move_group.setMaxVelocityScalingFactor(0.1);
  move_group.setMaxAccelerationScalingFactor(0.1);

  // 5. 规划并执行 (Plan and Execute)
  moveit::core::MoveItErrorCode success = move_group.move();

  if (success == moveit::core::MoveItErrorCode::SUCCESS) {
    RCLCPP_INFO(node->get_logger(), "运动执行成功！机械臂已到达指定位置。");
  } else {
    RCLCPP_ERROR(node->get_logger(), "运动失败！请检查是否有碰撞或奇异点。");
  }

  rclcpp::shutdown();
  return 0;
}