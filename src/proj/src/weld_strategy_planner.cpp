#include <proj/weld_strategy_planner.hpp>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <utility>

#include <Eigen/Geometry>
#include <moveit/robot_state/conversions.hpp>
#include <moveit_msgs/msg/move_it_error_codes.hpp>
#include <proj/ik_candidate_generator.hpp>
#include <proj/layered_graph_planner.hpp>
#include <proj/trajectory_assembler.hpp>
#include <proj/weld_pose_sampler.hpp>

namespace proj
{
namespace
{
namespace mgi = moveit::planning_interface;

constexpr double kDuplicatePointDistance = 1e-5;
constexpr double kPi = 3.14159265358979323846;

double pointDistance(const geometry_msgs::msg::Point& lhs, const geometry_msgs::msg::Point& rhs)
{
  const double dx = lhs.x - rhs.x;
  const double dy = lhs.y - rhs.y;
  const double dz = lhs.z - rhs.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

std::string joinSizeList(const std::vector<std::size_t>& values)
{
  std::ostringstream stream;
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index > 0) {
      stream << ",";
    }
    stream << values[index];
  }
  return stream.str();
}

std::vector<geometry_msgs::msg::Point> cleanedPoints(const std::vector<geometry_msgs::msg::Point>& points)
{
  std::vector<geometry_msgs::msg::Point> cleaned;
  cleaned.reserve(points.size());
  for (const auto& point : points) {
    if (!cleaned.empty() && pointDistance(cleaned.back(), point) < kDuplicatePointDistance) {
      continue;
    }
    cleaned.push_back(point);
  }
  return cleaned;
}

WeldSample makePointSample(const geometry_msgs::msg::Point& point,
                           const geometry_msgs::msg::Point& segment_start,
                           const geometry_msgs::msg::Point& segment_end,
                           std::size_t source_segment)
{
  WeldSample sample;
  sample.point = point;
  sample.segment_start = segment_start;
  sample.segment_end = segment_end;
  sample.source_segment = source_segment;
  return sample;
}

void appendCounts(std::vector<std::size_t>& target, const std::vector<std::size_t>& source)
{
  target.insert(target.end(), source.begin(), source.end());
}

std::vector<double> centeredRollSamples(std::size_t count)
{
  std::vector<double> samples;
  if (count <= 1) {
    return { 0.0 };
  }

  samples.reserve(count);
  samples.push_back(0.0);
  for (std::size_t index = 1; samples.size() < count; ++index) {
    const double angle = 2.0 * kPi * static_cast<double>(index) / static_cast<double>(count);
    samples.push_back(angle);
    if (samples.size() < count && std::abs(angle - kPi) > 1e-6) {
      samples.push_back(-angle);
    }
  }
  return samples;
}

std::vector<double> angleBandSamples()
{
  return { 0.0, 0.1745329252, -0.1745329252, 0.3490658504, -0.3490658504, 0.5235987756, -0.5235987756 };
}

Eigen::Vector3d configVectorOrFallback(const std::vector<double>& values, const Eigen::Vector3d& fallback)
{
  if (values.size() != 3) {
    return fallback.normalized();
  }
  Eigen::Vector3d vector(values[0], values[1], values[2]);
  if (vector.norm() < 1e-9) {
    return fallback.normalized();
  }
  return vector.normalized();
}

geometry_msgs::msg::Pose poseFromTransform(const Eigen::Isometry3d& transform)
{
  const Eigen::Quaterniond quaternion(transform.rotation());
  geometry_msgs::msg::Pose pose;
  pose.position.x = transform.translation().x();
  pose.position.y = transform.translation().y();
  pose.position.z = transform.translation().z();
  pose.orientation.x = quaternion.x();
  pose.orientation.y = quaternion.y();
  pose.orientation.z = quaternion.z();
  pose.orientation.w = quaternion.w();
  return pose;
}

geometry_msgs::msg::Pose currentEndEffectorPose(const moveit::core::RobotState& state,
                                                const std::string& end_effector_link)
{
  moveit::core::RobotState state_copy(state);
  state_copy.update();
  return poseFromTransform(state_copy.getGlobalLinkTransform(end_effector_link));
}

Eigen::Quaterniond quaternionFromPose(const geometry_msgs::msg::Pose& pose)
{
  return Eigen::Quaterniond(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z).normalized();
}

double quaternionDistance(const geometry_msgs::msg::Pose& lhs, const geometry_msgs::msg::Pose& rhs)
{
  const double dot = std::abs(quaternionFromPose(lhs).dot(quaternionFromPose(rhs)));
  return 2.0 * std::acos(std::clamp(dot, 0.0, 1.0));
}

bool poseIsClose(const geometry_msgs::msg::Pose& lhs,
                 const geometry_msgs::msg::Pose& rhs,
                 double position_tolerance,
                 double orientation_tolerance)
{
  return pointDistance(lhs.position, rhs.position) <= position_tolerance &&
         quaternionDistance(lhs, rhs) <= orientation_tolerance;
}

bool stateAtFirstSample(const moveit::core::RobotState& state,
                        const WeldSample& sample,
                        const WeldPlannerConfig& config)
{
  const auto pose = currentEndEffectorPose(state, config.end_effector_link);
  return pointDistance(pose.position, sample.point) <= std::max(0.02, config.max_tcp_line_error * 4.0);
}

bool isDistinctState(const std::vector<ApproachPlan>& plans,
                     const moveit::core::RobotState& state,
                     const moveit::core::JointModelGroup* joint_model_group)
{
  return std::none_of(plans.begin(), plans.end(), [&](const ApproachPlan& plan) {
    return plan.state.distance(state, joint_model_group) < 0.03;
  });
}

void prependSeedCandidateIfUseful(std::vector<IKCandidate>& candidates,
                                  const moveit::core::RobotState& seed_state,
                                  const WeldSample& first_sample,
                                  const WeldPlannerConfig& config,
                                  const StateValidityChecker& validity_checker)
{
  if (!stateAtFirstSample(seed_state, first_sample, config) || !validity_checker.validateCandidate(seed_state)) {
    return;
  }

  const auto seed_pose = currentEndEffectorPose(seed_state, config.end_effector_link);
  auto duplicate = std::find_if(candidates.begin(), candidates.end(), [&](const IKCandidate& candidate) {
    return candidate.state.distance(seed_state, seed_state.getJointModelGroup(config.planning_group)) < 0.02;
  });
  if (duplicate != candidates.end()) {
    duplicate->score = std::min(duplicate->score, 0.0);
    return;
  }

  IKCandidate seed_candidate(seed_state);
  seed_candidate.target_pose = seed_pose;
  seed_candidate.score = -1.0;
  seed_candidate.layer_index = 0;
  seed_candidate.pose_index = 0;
  candidates.insert(candidates.begin(), seed_candidate);
}
}  // namespace

std::string PlanReport::toString() const
{
  std::ostringstream stream;
  stream << "strategy=" << strategy << "; success=" << (success ? "true" : "false")
         << "; failed_segment=" << failed_segment;
  if (!failure_reason.empty()) {
    stream << "; reason=" << failure_reason;
  }
  if (!candidate_counts.empty()) {
    stream << "; candidate_counts=[" << joinSizeList(candidate_counts) << "]";
  }
  if (!segmented_breakpoints.empty()) {
    stream << "; segmented_breakpoints=[" << joinSizeList(segmented_breakpoints) << "]";
  }
  return stream.str();
}

WeldStrategyPlanner::WeldStrategyPlanner(const WeldPlannerConfig& config,
                                         const moveit::core::RobotModelConstPtr& robot_model,
                                         const moveit::core::JointModelGroup* joint_model_group)
  : config_(config)
  , robot_model_(robot_model)
  , joint_model_group_(joint_model_group)
{
}

ApproachPlan::ApproachPlan(const moveit::core::RobotState& robot_state)
  : state(robot_state)
{
}

WeldPlanResult WeldStrategyPlanner::planHybridTask(
  const std::vector<geometry_msgs::msg::Point>& raw_points,
  const moveit::core::RobotState& start_state,
  const planning_scene::PlanningSceneConstPtr& planning_scene,
  const std::shared_ptr<mgi::MoveGroupInterface>& move_group) const
{
  WeldPlanResult best_result;
  moveit::core::robotStateToRobotStateMsg(start_state, best_result.start_state);

  const auto points = cleanedPoints(raw_points);
  if (points.size() < 2) {
    best_result.report.strategy = "input";
    best_result.report.failure_reason = "At least two distinct weld points are required.";
    return best_result;
  }

  WeldPlanResult sequence_result;
  moveit::core::robotStateToRobotStateMsg(start_state, sequence_result.start_state);
  if (tryPilzSequenceLIN(points, start_state, planning_scene, move_group, sequence_result)) {
    sequence_result.success = true;
    sequence_result.report.success = true;
    return sequence_result;
  }
  best_result.report = sequence_result.report;

  PlanReport approach_report;
  approach_report.strategy = "free-space approach";
  const auto approaches = planApproachesToFirstPoint(points, start_state, planning_scene, move_group, &approach_report);
  if (approaches.empty()) {
    best_result.report = approach_report;
    best_result.report.failed_segment = 0;
    if (best_result.report.failure_reason.empty()) {
      best_result.report.failure_reason =
        "No collision-free OMPL approach to the first weld point succeeded. Tried local collision-checked IK joint goals first, then pose goals.";
    }
    return best_result;
  }

  auto try_from_reachable_approaches = [&](auto&& strategy_fn) {
    PlanReport last_report;
    for (const auto& approach : approaches) {
      WeldPlanResult candidate;
      moveit::core::robotStateToRobotStateMsg(start_state, candidate.start_state);
      if (!strategy_fn(approach.state, candidate)) {
        last_report = candidate.report;
        continue;
      }

      if (candidate.trajectories.empty()) {
        last_report = candidate.report;
        last_report.failure_reason = "Strategy succeeded but returned no weld trajectory.";
        continue;
      }

      candidate.trajectories.insert(candidate.trajectories.begin(), approach.trajectory);
      candidate.report.success = true;
      candidate.success = true;
      best_result = std::move(candidate);
      return true;
    }

    best_result.report = last_report;
    if (best_result.report.failure_reason.empty()) {
      best_result.report.failure_reason = "All reachable first-point approach states failed this weld strategy.";
    }
    return false;
  };

  if (try_from_reachable_approaches([&](const moveit::core::RobotState& approach_state, WeldPlanResult& candidate) {
        return trySequentialPilzLIN(points, approach_state, planning_scene, move_group, candidate);
      })) {
    return best_result;
  }

  if (try_from_reachable_approaches([&](const moveit::core::RobotState& approach_state, WeldPlanResult& candidate) {
        return tryGreedyCustomSegments(points, approach_state, planning_scene, candidate);
      })) {
    return best_result;
  }

  if (try_from_reachable_approaches([&](const moveit::core::RobotState& approach_state, WeldPlanResult& candidate) {
        return tryLayeredGraphContinuous(points, approach_state, planning_scene, candidate);
      })) {
    return best_result;
  }

  WeldPlanResult segmented;
  moveit::core::robotStateToRobotStateMsg(start_state, segmented.start_state);
  if (trySegmentedReapproach(points, start_state, planning_scene, move_group, segmented)) {
    segmented.report.success = true;
    segmented.success = true;
    return segmented;
  }

  if (best_result.report.failure_reason.empty()) {
    best_result.report.strategy = "all_strategies";
    best_result.report.failure_reason = "All weld planning strategies failed.";
  }
  return best_result;
}

std::vector<ApproachPlan> WeldStrategyPlanner::planApproachesToFirstPoint(
  const std::vector<geometry_msgs::msg::Point>& points,
  const moveit::core::RobotState& start_state,
  const planning_scene::PlanningSceneConstPtr& planning_scene,
  const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
  PlanReport* report) const
{
  std::vector<ApproachPlan> approaches;
  if (points.size() < 2 || move_group == nullptr || joint_model_group_ == nullptr || planning_scene == nullptr) {
    return approaches;
  }

  const std::size_t max_targets = static_cast<std::size_t>(std::max(1, config_.max_approach_targets));
  const std::size_t max_attempts = static_cast<std::size_t>(std::max(1, config_.max_approach_attempts));

  WeldPlannerConfig approach_config = config_;
  approach_config.roll_samples = centeredRollSamples(16);
  approach_config.work_angle_samples = angleBandSamples();
  approach_config.travel_angle_samples = angleBandSamples();
  approach_config.max_candidates_per_layer =
    std::max(config_.max_candidates_per_layer, static_cast<int>(max_attempts));
  approach_config.ik_attempts_per_pose = std::max(config_.ik_attempts_per_pose, 4);
  approach_config.random_seed_distance = std::max(config_.random_seed_distance, 1.2);

  WeldPoseSampler approach_sampler(approach_config);
  const auto first_sample = makePointSample(points.front(), points.front(), points[1], 0);
  const auto all_pose_candidates = approach_sampler.generatePoseCandidates(first_sample);

  std::vector<PoseCandidate> pose_candidates = all_pose_candidates;
  if (pose_candidates.size() > max_attempts) {
    pose_candidates.erase(pose_candidates.begin() + max_attempts, pose_candidates.end());
  }
  IKCandidateGenerator ik_generator(approach_config, planning_scene, joint_model_group_);
  auto ik_candidates = ik_generator.generateIKCandidates(pose_candidates, start_state, 0);
  if (ik_candidates.size() > max_attempts) {
    ik_candidates.erase(ik_candidates.begin() + max_attempts, ik_candidates.end());
  }

  std::size_t ik_plan_attempts = 0;
  std::size_t ik_plan_successes = 0;
  for (const auto& ik_candidate : ik_candidates) {
    if (approaches.size() >= max_targets) {
      break;
    }

    moveit_msgs::msg::RobotTrajectory trajectory;
    moveit::core::RobotState end_state(start_state);
    ++ik_plan_attempts;
    if (!planFreeMoveToState(start_state, ik_candidate.state, move_group, trajectory, end_state)) {
      continue;
    }

    if (!isDistinctState(approaches, end_state, joint_model_group_)) {
      continue;
    }

    ApproachPlan approach(end_state);
    approach.trajectory = std::move(trajectory);
    approach.target_pose = ik_candidate.target_pose;
    approach.cost = start_state.distance(end_state, joint_model_group_) + ik_candidate.score;
    approaches.push_back(std::move(approach));
    ++ik_plan_successes;
  }

  std::size_t pose_plan_attempts = 0;
  std::size_t pose_plan_successes = 0;
  for (std::size_t attempt = 0; attempt < pose_candidates.size() && attempt < max_attempts; ++attempt) {
    if (approaches.size() >= max_targets) {
      break;
    }
    const auto& pose_candidate = pose_candidates[attempt];

    moveit_msgs::msg::RobotTrajectory trajectory;
    moveit::core::RobotState end_state(start_state);
    ++pose_plan_attempts;
    if (!planFreeMoveToPose(start_state, pose_candidate.pose, move_group, trajectory, end_state)) {
      continue;
    }

    if (!isDistinctState(approaches, end_state, joint_model_group_)) {
      continue;
    }

    ApproachPlan approach(end_state);
    approach.trajectory = std::move(trajectory);
    approach.target_pose = pose_candidate.pose;
    approach.cost = start_state.distance(end_state, joint_model_group_) + pose_candidate.score;
    approaches.push_back(std::move(approach));
    ++pose_plan_successes;
  }

  std::sort(approaches.begin(), approaches.end(), [](const ApproachPlan& lhs, const ApproachPlan& rhs) {
    return lhs.cost < rhs.cost;
  });
  if (report != nullptr) {
    report->candidate_counts = {
      all_pose_candidates.size(),
      pose_candidates.size(),
      ik_candidates.size(),
      ik_plan_attempts,
      ik_plan_successes,
      pose_plan_attempts,
      pose_plan_successes,
      approaches.size()
    };
    if (approaches.empty()) {
      std::ostringstream stream;
      stream << "No first-point approach succeeded. pose_candidates=" << all_pose_candidates.size()
             << ", used_pose_candidates=" << pose_candidates.size()
             << ", collision_checked_ik_candidates=" << ik_candidates.size()
             << ", ik_joint_plan_success=" << ik_plan_successes << "/" << ik_plan_attempts
             << ", pose_goal_plan_success=" << pose_plan_successes << "/" << pose_plan_attempts << ".";
      report->failure_reason = stream.str();
    }
  }
  return approaches;
}

bool WeldStrategyPlanner::planFreeMoveToState(
  const moveit::core::RobotState& start_state,
  const moveit::core::RobotState& target_state,
  const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
  moveit_msgs::msg::RobotTrajectory& trajectory,
  moveit::core::RobotState& end_state) const
{
  if (move_group == nullptr || joint_model_group_ == nullptr) {
    return false;
  }

  move_group->clearPoseTargets();
  move_group->setPlanningPipelineId("ompl");
  move_group->setPlanningTime(config_.approach_planning_time);
  move_group->setMaxVelocityScalingFactor(std::clamp(config_.velocity_scale, 0.01, 1.0));
  move_group->setMaxAccelerationScalingFactor(std::clamp(config_.acceleration_scale, 0.01, 1.0));
  move_group->setStartState(start_state);
  if (!move_group->setJointValueTarget(target_state)) {
    return false;
  }

  const std::vector<std::string> planner_ids{ "", "RRTConnect", "RRTConnectkConfigDefault" };
  for (const auto& planner_id : planner_ids) {
    move_group->setPlannerId(planner_id);
    for (int retry = 0; retry < 2; ++retry) {
      mgi::MoveGroupInterface::Plan plan;
      const auto code = move_group->plan(plan);
      if (code != moveit::core::MoveItErrorCode::SUCCESS || plan.trajectory.joint_trajectory.points.empty()) {
        continue;
      }

      if (!extractLastState(plan.trajectory, start_state, end_state)) {
        continue;
      }

      if (end_state.distance(target_state, joint_model_group_) > 0.05) {
        continue;
      }

      trajectory = std::move(plan.trajectory);
      return true;
    }
  }
  return false;
}

bool WeldStrategyPlanner::planFreeMoveToPose(
  const moveit::core::RobotState& start_state,
  const geometry_msgs::msg::Pose& target_pose,
  const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
  moveit_msgs::msg::RobotTrajectory& trajectory,
  moveit::core::RobotState& end_state) const
{
  if (move_group == nullptr) {
    return false;
  }

  move_group->clearPoseTargets();
  move_group->setPlanningPipelineId("ompl");
  move_group->setPlanningTime(config_.approach_planning_time);
  move_group->setGoalPositionTolerance(config_.approach_position_tolerance);
  move_group->setGoalOrientationTolerance(config_.approach_orientation_tolerance);
  move_group->setMaxVelocityScalingFactor(std::clamp(config_.velocity_scale, 0.01, 1.0));
  move_group->setMaxAccelerationScalingFactor(std::clamp(config_.acceleration_scale, 0.01, 1.0));
  move_group->setStartState(start_state);
  if (!move_group->setPoseTarget(target_pose, config_.end_effector_link)) {
    move_group->clearPoseTargets();
    return false;
  }

  const std::vector<std::string> planner_ids{ "", "RRTConnect", "RRTConnectkConfigDefault" };
  for (const auto& planner_id : planner_ids) {
    move_group->setPlannerId(planner_id);
    for (int retry = 0; retry < 2; ++retry) {
      mgi::MoveGroupInterface::Plan plan;
      const auto code = move_group->plan(plan);
      if (code != moveit::core::MoveItErrorCode::SUCCESS || plan.trajectory.joint_trajectory.points.empty()) {
        continue;
      }

      if (!extractLastState(plan.trajectory, start_state, end_state)) {
        continue;
      }

      const auto reached_pose = currentEndEffectorPose(end_state, config_.end_effector_link);
      if (!poseIsClose(
            reached_pose,
            target_pose,
            config_.approach_position_tolerance * 4.0,
            config_.approach_orientation_tolerance * 4.0)) {
        continue;
      }

      trajectory = std::move(plan.trajectory);
      move_group->clearPoseTargets();
      return true;
    }
  }
  move_group->clearPoseTargets();
  return false;
}

bool WeldStrategyPlanner::tryPilzSequenceLIN(const std::vector<geometry_msgs::msg::Point>&,
                                             const moveit::core::RobotState&,
                                             const planning_scene::PlanningSceneConstPtr&,
                                             const std::shared_ptr<mgi::MoveGroupInterface>&,
                                             WeldPlanResult& result) const
{
  result.report.strategy = "Pilz MotionSequence LIN";
  result.report.failure_reason =
    "MoveGroupSequence action client is not wired in this package yet; falling back to sequential LIN/custom planners.";
  return false;
}

bool WeldStrategyPlanner::trySequentialPilzLIN(const std::vector<geometry_msgs::msg::Point>& points,
                                               const moveit::core::RobotState& start_state,
                                               const planning_scene::PlanningSceneConstPtr& planning_scene,
                                               const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
                                               WeldPlanResult& result) const
{
  result.report.strategy = "Sequential Pilz LIN";
  if (move_group == nullptr || planning_scene == nullptr || joint_model_group_ == nullptr) {
    result.report.failure_reason = "MoveGroup, PlanningScene, or JointModelGroup is not ready.";
    return false;
  }

  WeldPoseSampler sampler(config_);
  IKCandidateGenerator ik_generator(config_, planning_scene, joint_model_group_);

  const WeldSample first_sample = makePointSample(points.front(), points.front(), points[1], 0);
  const auto start_poses = sampler.generatePoseCandidates(first_sample);
  auto start_candidates = ik_generator.generateIKCandidates(start_poses, start_state, 0);
  StateValidityChecker validity_checker(config_, planning_scene, joint_model_group_);
  prependSeedCandidateIfUseful(start_candidates, start_state, first_sample, config_, validity_checker);
  result.report.candidate_counts.push_back(start_candidates.size());
  if (start_candidates.empty()) {
    result.report.failure_reason = "No valid IK candidate for first weld point.";
    return false;
  }

  moveit::core::RobotState current_state = start_candidates.front().state;
  move_group->setPlanningPipelineId("pilz_industrial_motion_planner");
  move_group->setPlannerId("LIN");
  move_group->setPlanningTime(config_.transfer_planning_time);
  move_group->setMaxVelocityScalingFactor(std::clamp(config_.velocity_scale, 0.01, 1.0));
  move_group->setMaxAccelerationScalingFactor(std::clamp(config_.acceleration_scale, 0.01, 1.0));

  for (std::size_t segment_index = 0; segment_index + 1 < points.size(); ++segment_index) {
    const WeldSample target_sample =
      makePointSample(points[segment_index + 1], points[segment_index], points[segment_index + 1], segment_index);
    const auto pose_candidates = sampler.generatePoseCandidates(target_sample);
    bool segment_success = false;

    for (const auto& pose_candidate : pose_candidates) {
      move_group->clearPoseTargets();
      move_group->setStartState(current_state);
      if (!move_group->setPoseTarget(pose_candidate.pose, config_.end_effector_link)) {
        continue;
      }

      mgi::MoveGroupInterface::Plan plan;
      const auto code = move_group->plan(plan);
      if (code != moveit::core::MoveItErrorCode::SUCCESS ||
          plan.trajectory.joint_trajectory.points.empty()) {
        continue;
      }

      moveit::core::RobotState end_state(current_state);
      if (!extractLastState(plan.trajectory, current_state, end_state)) {
        continue;
      }

      if (planning_scene->isStateColliding(end_state, joint_model_group_->getName(), false)) {
        continue;
      }

      result.trajectories.push_back(plan.trajectory);
      current_state = end_state;
      segment_success = true;
      break;
    }

    result.report.candidate_counts.push_back(pose_candidates.size());
    if (!segment_success) {
      result.report.failed_segment = segment_index;
      result.report.failure_reason = "Pilz LIN failed or timed out at segment " + std::to_string(segment_index) + ".";
      return false;
    }
  }

  result.report.success = true;
  result.success = true;
  return true;
}

bool WeldStrategyPlanner::tryGreedyCustomSegments(const std::vector<geometry_msgs::msg::Point>& points,
                                                  const moveit::core::RobotState& start_state,
                                                  const planning_scene::PlanningSceneConstPtr& planning_scene,
                                                  WeldPlanResult& result) const
{
  result.report.strategy = "Custom WeldLinearPlanner";
  WeldPoseSampler sampler(config_);
  const auto samples = sampler.buildSamples(points);
  if (samples.empty()) {
    result.report.failure_reason = "No TCP samples could be built from weld points.";
    return false;
  }

  StateValidityChecker validity_checker(config_, planning_scene, joint_model_group_);
  IKCandidateGenerator ik_generator(config_, planning_scene, joint_model_group_);
  std::vector<IKCandidate> chain;
  chain.reserve(samples.size());

  moveit::core::RobotState seed_state(start_state);
  for (std::size_t layer_index = 0; layer_index < samples.size(); ++layer_index) {
    const auto pose_candidates = sampler.generatePoseCandidates(samples[layer_index]);
    auto candidates = ik_generator.generateIKCandidates(pose_candidates, seed_state, layer_index);
    if (layer_index == 0) {
      prependSeedCandidateIfUseful(candidates, start_state, samples.front(), config_, validity_checker);
    }
    result.report.candidate_counts.push_back(candidates.size());
    if (candidates.empty()) {
      result.report.failed_segment = samples[layer_index].source_segment;
      result.report.failure_reason = "No valid IK candidates at TCP layer " + std::to_string(layer_index) + ".";
      return false;
    }

    auto selected = candidates.end();
    if (chain.empty()) {
      selected = candidates.begin();
    } else {
      selected = std::find_if(candidates.begin(), candidates.end(), [&](const IKCandidate& candidate) {
        return validity_checker.validateEdge(
          chain.back(), candidate, samples[layer_index].segment_start, samples[layer_index].segment_end);
      });
    }

    if (selected == candidates.end()) {
      result.report.failed_segment = samples[layer_index].source_segment;
      result.report.failure_reason =
        "Greedy edge validation failed at TCP layer " + std::to_string(layer_index) + ".";
      return false;
    }

    chain.push_back(*selected);
    seed_state = selected->state;
  }

  TrajectoryAssembler assembler(config_, robot_model_);
  auto trajectory = assembler.assembleRobotTrajectory(chain);
  if (!assembler.validateFinalTrajectory(trajectory)) {
    result.report.failure_reason = "Custom WeldLinearPlanner produced an empty trajectory.";
    return false;
  }

  result.trajectories = { trajectory };
  result.report.success = true;
  result.success = true;
  return true;
}

bool WeldStrategyPlanner::tryLayeredGraphContinuous(const std::vector<geometry_msgs::msg::Point>& points,
                                                    const moveit::core::RobotState& start_state,
                                                    const planning_scene::PlanningSceneConstPtr& planning_scene,
                                                    WeldPlanResult& result) const
{
  result.report.strategy = "Layered graph continuous";
  WeldPoseSampler sampler(config_);
  const auto samples = sampler.buildSamples(points);
  if (samples.empty()) {
    result.report.failure_reason = "No TCP samples could be built from weld points.";
    return false;
  }

  IKCandidateGenerator ik_generator(config_, planning_scene, joint_model_group_);
  std::vector<std::vector<IKCandidate>> layers;
  layers.reserve(samples.size());

  moveit::core::RobotState seed_state(start_state);
  StateValidityChecker validity_checker(config_, planning_scene, joint_model_group_);
  for (std::size_t layer_index = 0; layer_index < samples.size(); ++layer_index) {
    const auto pose_candidates = sampler.generatePoseCandidates(samples[layer_index]);
    auto candidates = ik_generator.generateIKCandidates(pose_candidates, seed_state, layer_index);
    if (layer_index == 0) {
      prependSeedCandidateIfUseful(candidates, start_state, samples.front(), config_, validity_checker);
    }
    if (candidates.empty()) {
      result.report.failed_segment = samples[layer_index].source_segment;
      result.report.failure_reason = "No valid IK candidates at TCP layer " + std::to_string(layer_index) + ".";
      result.report.candidate_counts.push_back(0);
      return false;
    }

    seed_state = candidates.front().state;
    result.report.candidate_counts.push_back(candidates.size());
    layers.push_back(std::move(candidates));
  }

  LayeredGraphPlanner graph_planner(config_);
  const auto graph_result = graph_planner.solveLayeredGraph(layers, samples, validity_checker);
  result.report.candidate_counts = graph_result.candidate_counts;
  if (!graph_result.success) {
    result.report.failure_reason = graph_result.failure_reason;
    return false;
  }

  TrajectoryAssembler assembler(config_, robot_model_);
  auto trajectory = assembler.assembleRobotTrajectory(graph_result.chain);
  if (!assembler.validateFinalTrajectory(trajectory)) {
    result.report.failure_reason = "Layered graph produced an empty trajectory.";
    return false;
  }

  result.trajectories = { trajectory };
  result.report.success = true;
  result.success = true;
  return true;
}

bool WeldStrategyPlanner::trySegmentedReapproach(
  const std::vector<geometry_msgs::msg::Point>& points,
  const moveit::core::RobotState& start_state,
  const planning_scene::PlanningSceneConstPtr& planning_scene,
  const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
  WeldPlanResult& result) const
{
  result.report.strategy = "Segmented fallback stop-retreat-transfer-restart";
  if (points.size() < 2) {
    result.report.failure_reason = "At least two points are required.";
    return false;
  }

  moveit::core::RobotState current_state(start_state);
  std::size_t planned_segments = 0;
  for (std::size_t segment_index = 0; segment_index + 1 < points.size(); ++segment_index) {
    const std::vector<geometry_msgs::msg::Point> segment_points{ points[segment_index], points[segment_index + 1] };

    bool segment_success = false;
    const auto approaches = planApproachesToFirstPoint(segment_points, current_state, planning_scene, move_group, nullptr);
    for (const auto& approach : approaches) {
      WeldPlanResult segment_result;
      moveit::core::robotStateToRobotStateMsg(current_state, segment_result.start_state);
      if (!tryLayeredGraphContinuous(segment_points, approach.state, planning_scene, segment_result) ||
          segment_result.trajectories.empty()) {
        appendCounts(result.report.candidate_counts, segment_result.report.candidate_counts);
        continue;
      }

      result.trajectories.push_back(approach.trajectory);
      for (const auto& trajectory : segment_result.trajectories) {
        result.trajectories.push_back(trajectory);
      }
      appendCounts(result.report.candidate_counts, segment_result.report.candidate_counts);

      if (!extractLastState(result.trajectories.back(), current_state, current_state)) {
        result.report.failure_reason = "Could not update state after segmented weld trajectory.";
        return false;
      }
      ++planned_segments;
      segment_success = true;
      break;
    }

    if (!segment_success) {
      result.report.segmented_breakpoints.push_back(segment_index);
      result.report.failed_segment = segment_index;
      moveit_msgs::msg::RobotTrajectory retreat_trajectory;
      moveit::core::RobotState retreat_state(current_state);
      if (tryPlanRetreat(current_state, move_group, retreat_trajectory, retreat_state)) {
        result.trajectories.push_back(retreat_trajectory);
        current_state = retreat_state;
      }
    }
  }

  if (planned_segments == 0) {
    result.report.failure_reason = "Segmented fallback could not plan any weld segment.";
    return false;
  }

  result.report.success = true;
  result.success = true;
  if (result.report.segmented_breakpoints.empty()) {
    result.report.failure_reason.clear();
  } else {
    result.report.failure_reason = "Segmented fallback planned " + std::to_string(planned_segments) + " of " +
                                   std::to_string(points.size() - 1) + " weld segments; see breakpoints.";
  }
  return true;
}

bool WeldStrategyPlanner::tryPlanRetreat(const moveit::core::RobotState& start_state,
                                         const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
                                         moveit_msgs::msg::RobotTrajectory& retreat_trajectory,
                                         moveit::core::RobotState& retreat_state) const
{
  if (move_group == nullptr || config_.fallback_retreat_distance <= 0.0) {
    return false;
  }

  Eigen::Isometry3d target_transform = start_state.getGlobalLinkTransform(config_.end_effector_link);
  const Eigen::Vector3d retreat_axis =
    configVectorOrFallback(config_.orientation_reference_axis, Eigen::Vector3d::UnitZ());
  target_transform.translation() += retreat_axis * config_.fallback_retreat_distance;

  move_group->clearPoseTargets();
  move_group->setPlanningPipelineId("ompl");
  move_group->setPlannerId("");
  move_group->setPlanningTime(config_.transfer_planning_time);
  move_group->setMaxVelocityScalingFactor(std::clamp(config_.velocity_scale, 0.01, 1.0));
  move_group->setMaxAccelerationScalingFactor(std::clamp(config_.acceleration_scale, 0.01, 1.0));
  move_group->setStartState(start_state);
  if (!move_group->setPoseTarget(poseFromTransform(target_transform), config_.end_effector_link)) {
    return false;
  }

  mgi::MoveGroupInterface::Plan plan;
  const auto code = move_group->plan(plan);
  if (code != moveit::core::MoveItErrorCode::SUCCESS || plan.trajectory.joint_trajectory.points.empty()) {
    return false;
  }

  if (!extractLastState(plan.trajectory, start_state, retreat_state)) {
    return false;
  }
  retreat_trajectory = plan.trajectory;
  return true;
}

bool WeldStrategyPlanner::prependApproach(const moveit::core::RobotState& start_state,
                                          const moveit::core::RobotState& first_weld_state,
                                          const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
                                          WeldPlanResult& result,
                                          PlanReport& report) const
{
  if (move_group == nullptr || joint_model_group_ == nullptr) {
    report.success = false;
    report.failure_reason = "MoveGroup or JointModelGroup is not ready for free-space approach.";
    return false;
  }

  if (start_state.distance(first_weld_state, joint_model_group_) < 1e-3) {
    report.success = true;
    return true;
  }

  move_group->clearPoseTargets();
  move_group->setPlanningPipelineId("ompl");
  move_group->setPlannerId("");
  move_group->setPlanningTime(config_.approach_planning_time);
  move_group->setMaxVelocityScalingFactor(std::clamp(config_.velocity_scale, 0.01, 1.0));
  move_group->setMaxAccelerationScalingFactor(std::clamp(config_.acceleration_scale, 0.01, 1.0));
  move_group->setStartState(start_state);
  if (!move_group->setJointValueTarget(first_weld_state)) {
    report.success = false;
    report.failure_reason = "Failed to set first weld IK as free-space approach joint target.";
    return false;
  }

  mgi::MoveGroupInterface::Plan approach_plan;
  const auto code = move_group->plan(approach_plan);
  if (code != moveit::core::MoveItErrorCode::SUCCESS ||
      approach_plan.trajectory.joint_trajectory.points.empty()) {
    report.success = false;
    report.failure_reason = "OMPL free-space approach to first weld state failed.";
    return false;
  }

  moveit::core::RobotState reached_state(start_state);
  if (!extractLastState(approach_plan.trajectory, start_state, reached_state)) {
    report.success = false;
    report.failure_reason = "Could not recover end state of free-space approach.";
    return false;
  }

  if (reached_state.distance(first_weld_state, joint_model_group_) > 0.05) {
    report.success = false;
    report.failure_reason = "Free-space approach ended too far from first weld state.";
    return false;
  }

  result.trajectories.insert(result.trajectories.begin(), approach_plan.trajectory);
  report.success = true;
  return true;
}

bool WeldStrategyPlanner::extractLastState(const moveit_msgs::msg::RobotTrajectory& trajectory,
                                           const moveit::core::RobotState& fallback_state,
                                           moveit::core::RobotState& output_state) const
{
  if (trajectory.joint_trajectory.points.empty()) {
    return false;
  }

  return extractTrajectoryPointState(
    trajectory, trajectory.joint_trajectory.points.size() - 1, fallback_state, output_state);
}

bool WeldStrategyPlanner::extractTrajectoryPointState(const moveit_msgs::msg::RobotTrajectory& trajectory,
                                                      std::size_t point_index,
                                                      const moveit::core::RobotState& fallback_state,
                                                      moveit::core::RobotState& output_state) const
{
  if (point_index >= trajectory.joint_trajectory.points.size()) {
    return false;
  }

  const auto& joint_names = trajectory.joint_trajectory.joint_names;
  const auto& point = trajectory.joint_trajectory.points[point_index];
  if (joint_names.size() != point.positions.size()) {
    return false;
  }

  output_state = fallback_state;
  for (std::size_t index = 0; index < joint_names.size(); ++index) {
    output_state.setVariablePosition(joint_names[index], point.positions[index]);
  }
  output_state.update();
  return true;
}

}  // namespace proj
