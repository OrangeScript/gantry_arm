#include <proj/trajectory_assembler.hpp>

#include <algorithm>

#include <moveit/trajectory_processing/time_optimal_trajectory_generation.hpp>

namespace proj
{

TrajectoryAssembler::TrajectoryAssembler(const WeldPlannerConfig& config,
                                         const moveit::core::RobotModelConstPtr& robot_model)
  : config_(config)
  , robot_model_(robot_model)
{
}

moveit_msgs::msg::RobotTrajectory
TrajectoryAssembler::assembleRobotTrajectory(const std::vector<IKCandidate>& chain) const
{
  moveit_msgs::msg::RobotTrajectory message;
  if (robot_model_ == nullptr || chain.empty()) {
    return message;
  }

  robot_trajectory::RobotTrajectory trajectory(robot_model_, config_.planning_group);
  for (std::size_t index = 0; index < chain.size(); ++index) {
    trajectory.addSuffixWayPoint(chain[index].state, index == 0 ? 0.0 : 0.05);
  }

  timeParameterize(trajectory);
  trajectory.getRobotTrajectoryMsg(message);
  return message;
}

bool TrajectoryAssembler::timeParameterize(robot_trajectory::RobotTrajectory& trajectory) const
{
  if (trajectory.empty()) {
    return false;
  }

  trajectory_processing::TimeOptimalTrajectoryGeneration time_parameterization;
  return time_parameterization.computeTimeStamps(
    trajectory,
    std::clamp(config_.velocity_scale, 0.01, 1.0),
    std::clamp(config_.acceleration_scale, 0.01, 1.0));
}

bool TrajectoryAssembler::validateFinalTrajectory(const moveit_msgs::msg::RobotTrajectory& trajectory) const
{
  return !trajectory.joint_trajectory.points.empty();
}

}  // namespace proj
