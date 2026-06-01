#pragma once

#include <vector>

#include <moveit/robot_trajectory/robot_trajectory.hpp>
#include <moveit_msgs/msg/robot_trajectory.hpp>
#include <proj/weld_strategy_planner.hpp>

namespace proj
{

class TrajectoryAssembler
{
public:
  TrajectoryAssembler(const WeldPlannerConfig& config,
                      const moveit::core::RobotModelConstPtr& robot_model);

  moveit_msgs::msg::RobotTrajectory assembleRobotTrajectory(const std::vector<IKCandidate>& chain) const;
  bool timeParameterize(robot_trajectory::RobotTrajectory& trajectory) const;
  bool validateFinalTrajectory(const moveit_msgs::msg::RobotTrajectory& trajectory) const;

private:
  WeldPlannerConfig config_;
  moveit::core::RobotModelConstPtr robot_model_;
};

}  // namespace proj
