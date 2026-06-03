#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit/robot_model/joint_model_group.hpp>
#include <moveit/robot_state/robot_state.hpp>
#include <moveit_msgs/msg/robot_state.hpp>
#include <moveit_msgs/msg/robot_trajectory.hpp>

namespace proj
{

struct WeldPlannerConfig
{
  std::string planning_group{ "whole" };
  std::string end_effector_link{ "eef" };
  std::string base_frame{ "base_link" };

  double tcp_sample_step{ 0.02 };
  double ik_timeout{ 0.1 };
  int max_candidates_per_layer{ 12 };
  int ik_attempts_per_pose{ 8 };
  double random_seed_distance{ 2.5 };

  std::vector<double> roll_samples{ 0.0, 1.57079632679, -1.57079632679, 3.14159265359 };
  std::vector<double> work_angle_samples{ 0.0, 0.1745329252, -0.1745329252 };
  std::vector<double> travel_angle_samples{ 0.0, 0.1745329252, -0.1745329252 };
  std::vector<double> stickout_samples{ 0.0 };
  std::vector<double> orientation_reference_axis{ 0.0, 0.0, -1.0 };
  std::vector<double> tool_rpy_offset{ 0.0, 0.0, 0.0 };
  bool use_task_point_orientations{ true };

  double max_joint_interpolation_step{ 0.08 };
  double max_tcp_line_error{ 0.01 };
  double max_orientation_error{ 0.35 };
  double max_edge_joint_distance{ 1.8 };

  double joint_distance_weight{ 1.0 };
  double pose_preference_weight{ 0.2 };
  double joint_limit_weight{ 0.05 };

  double velocity_scale{ 0.1 };
  double acceleration_scale{ 0.1 };
  double fallback_retreat_distance{ 0.08 };
  double approach_planning_time{ 2.0 };
  double transfer_planning_time{ 2.0 };
  int max_approach_targets{ 6 };
  int max_approach_attempts{ 48 };
  double approach_position_tolerance{ 0.01 };
  double approach_orientation_tolerance{ 0.12 };

  bool enable_parallel_cartesian_segments{ true };
  bool enable_legacy_fallback_after_parallel{ false };
  int parallel_cartesian_threads{ 4 };
  int max_cartesian_segment_pose_attempts{ 64 };
  int max_cartesian_segment_solutions{ 3 };
  int cartesian_connection_beam_width{ 4 };
  double cartesian_min_fraction{ 0.999 };
  bool ordered_segment_search{ true };
  int max_graph_fallback_attempts_per_segment{ 1 };
  int graph_fallback_max_pose_candidates{ 12 };
  int graph_fallback_max_intervals{ 6 };
};

struct WeldSample
{
  geometry_msgs::msg::Point point;
  geometry_msgs::msg::Point segment_start;
  geometry_msgs::msg::Point segment_end;
  std::size_t source_segment{ 0 };
};

struct PoseCandidate
{
  geometry_msgs::msg::Pose pose;
  double score{ 0.0 };
  double roll{ 0.0 };
  double work_angle{ 0.0 };
  double travel_angle{ 0.0 };
  double stickout{ 0.0 };
};

struct IKCandidate
{
  moveit::core::RobotState state;
  geometry_msgs::msg::Pose target_pose;
  double score{ 0.0 };
  std::size_t layer_index{ 0 };
  std::size_t pose_index{ 0 };

  explicit IKCandidate(const moveit::core::RobotState& robot_state);
};

struct LayeredGraphResult
{
  bool success{ false };
  std::vector<IKCandidate> chain;
  std::string failure_reason;
  std::vector<std::size_t> candidate_counts;
};

struct PlanReport
{
  bool success{ false };
  std::string strategy;
  std::size_t failed_segment{ 0 };
  std::string failure_reason;
  std::vector<std::size_t> candidate_counts;
  std::vector<std::size_t> segmented_breakpoints;

  std::string toString() const;
};

struct WeldPlanResult
{
  bool success{ false };
  moveit_msgs::msg::RobotState start_state;
  std::vector<moveit_msgs::msg::RobotTrajectory> trajectories;
  PlanReport report;
};

struct ApproachPlan
{
  moveit::core::RobotState state;
  moveit_msgs::msg::RobotTrajectory trajectory;
  geometry_msgs::msg::Pose target_pose;
  double cost{ 0.0 };

  explicit ApproachPlan(const moveit::core::RobotState& robot_state);
};

class WeldStrategyPlanner
{
public:
  WeldStrategyPlanner(
    const WeldPlannerConfig& config,
    const moveit::core::RobotModelConstPtr& robot_model,
    const moveit::core::JointModelGroup* joint_model_group);

  WeldPlanResult planHybridTask(
    const std::vector<geometry_msgs::msg::Point>& points,
    const moveit::core::RobotState& start_state,
    const planning_scene::PlanningSceneConstPtr& planning_scene,
    const std::shared_ptr<moveit::planning_interface::MoveGroupInterface>& move_group,
    const std::vector<geometry_msgs::msg::Pose>* task_poses = nullptr) const;

  bool tryPilzSequenceLIN(const std::vector<geometry_msgs::msg::Point>& points,
                          const moveit::core::RobotState& start_state,
                          const planning_scene::PlanningSceneConstPtr& planning_scene,
                          const std::shared_ptr<moveit::planning_interface::MoveGroupInterface>& move_group,
                          WeldPlanResult& result) const;
  bool trySequentialPilzLIN(const std::vector<geometry_msgs::msg::Point>& points,
                            const moveit::core::RobotState& start_state,
                            const planning_scene::PlanningSceneConstPtr& planning_scene,
                            const std::shared_ptr<moveit::planning_interface::MoveGroupInterface>& move_group,
                            WeldPlanResult& result) const;
  bool tryGreedyCustomSegments(const std::vector<geometry_msgs::msg::Point>& points,
                               const moveit::core::RobotState& start_state,
                               const planning_scene::PlanningSceneConstPtr& planning_scene,
                               WeldPlanResult& result) const;
  bool tryLayeredGraphContinuous(const std::vector<geometry_msgs::msg::Point>& points,
                                 const moveit::core::RobotState& start_state,
                                 const planning_scene::PlanningSceneConstPtr& planning_scene,
                                 WeldPlanResult& result) const;
  bool trySegmentedReapproach(const std::vector<geometry_msgs::msg::Point>& points,
                              const moveit::core::RobotState& start_state,
                              const planning_scene::PlanningSceneConstPtr& planning_scene,
                              const std::shared_ptr<moveit::planning_interface::MoveGroupInterface>& move_group,
                              WeldPlanResult& result) const;

private:
  bool tryParallelCartesianSegments(
    const std::vector<geometry_msgs::msg::Point>& points,
    const moveit::core::RobotState& start_state,
    const planning_scene::PlanningSceneConstPtr& planning_scene,
    const std::shared_ptr<moveit::planning_interface::MoveGroupInterface>& move_group,
    const std::vector<geometry_msgs::msg::Pose>* task_poses,
    WeldPlanResult& result) const;
  std::vector<ApproachPlan> planApproachesToFirstPoint(
    const std::vector<geometry_msgs::msg::Point>& points,
    const moveit::core::RobotState& start_state,
    const planning_scene::PlanningSceneConstPtr& planning_scene,
    const std::shared_ptr<moveit::planning_interface::MoveGroupInterface>& move_group,
    PlanReport* report) const;
  bool planFreeMoveToState(const moveit::core::RobotState& start_state,
                           const moveit::core::RobotState& target_state,
                           const planning_scene::PlanningSceneConstPtr& planning_scene,
                           const std::shared_ptr<moveit::planning_interface::MoveGroupInterface>& move_group,
                           moveit_msgs::msg::RobotTrajectory& trajectory,
                           moveit::core::RobotState& end_state) const;
  bool planFreeMoveToPose(const moveit::core::RobotState& start_state,
                          const geometry_msgs::msg::Pose& target_pose,
                          const planning_scene::PlanningSceneConstPtr& planning_scene,
                          const std::shared_ptr<moveit::planning_interface::MoveGroupInterface>& move_group,
                          moveit_msgs::msg::RobotTrajectory& trajectory,
                          moveit::core::RobotState& end_state) const;
  bool prependApproach(const moveit::core::RobotState& start_state,
                       const moveit::core::RobotState& first_weld_state,
                       const std::shared_ptr<moveit::planning_interface::MoveGroupInterface>& move_group,
                       WeldPlanResult& result,
                       PlanReport& report) const;
  bool extractLastState(const moveit_msgs::msg::RobotTrajectory& trajectory,
                        const moveit::core::RobotState& fallback_state,
                        moveit::core::RobotState& output_state) const;
  bool extractTrajectoryPointState(const moveit_msgs::msg::RobotTrajectory& trajectory,
                                   std::size_t point_index,
                                   const moveit::core::RobotState& fallback_state,
                                   moveit::core::RobotState& output_state) const;
  bool tryPlanRetreat(const moveit::core::RobotState& start_state,
                      const planning_scene::PlanningSceneConstPtr& planning_scene,
                      const std::shared_ptr<moveit::planning_interface::MoveGroupInterface>& move_group,
                      moveit_msgs::msg::RobotTrajectory& retreat_trajectory,
                      moveit::core::RobotState& retreat_state) const;

  WeldPlannerConfig config_;
  moveit::core::RobotModelConstPtr robot_model_;
  const moveit::core::JointModelGroup* joint_model_group_;
};

}  // namespace proj
