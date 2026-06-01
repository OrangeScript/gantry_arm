#pragma once

#include <vector>

#include <moveit/planning_scene/planning_scene.hpp>
#include <proj/weld_strategy_planner.hpp>

namespace proj
{

class StateValidityChecker
{
public:
  StateValidityChecker(const WeldPlannerConfig& config,
                       const planning_scene::PlanningSceneConstPtr& planning_scene,
                       const moveit::core::JointModelGroup* joint_model_group);

  bool validateCandidate(const moveit::core::RobotState& state) const;
  bool validateEdge(const IKCandidate& from,
                    const IKCandidate& to,
                    const geometry_msgs::msg::Point& line_start,
                    const geometry_msgs::msg::Point& line_end) const;

private:
  WeldPlannerConfig config_;
  planning_scene::PlanningSceneConstPtr planning_scene_;
  const moveit::core::JointModelGroup* joint_model_group_;
};

class IKCandidateGenerator
{
public:
  IKCandidateGenerator(const WeldPlannerConfig& config,
                       const planning_scene::PlanningSceneConstPtr& planning_scene,
                       const moveit::core::JointModelGroup* joint_model_group);

  std::vector<IKCandidate> generateIKCandidates(const std::vector<PoseCandidate>& poses,
                                                const moveit::core::RobotState& seed_state,
                                                std::size_t layer_index) const;

private:
  WeldPlannerConfig config_;
  planning_scene::PlanningSceneConstPtr planning_scene_;
  const moveit::core::JointModelGroup* joint_model_group_;
};

}  // namespace proj
