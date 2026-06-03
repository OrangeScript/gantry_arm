#include <proj/weld_strategy_planner.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iterator>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>
#include <utility>

#include <Eigen/Geometry>
#include <moveit/collision_detection/collision_common.hpp>
#include <moveit/robot_state/cartesian_interpolator.hpp>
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

Eigen::Isometry3d transformFromPose(const geometry_msgs::msg::Pose& pose)
{
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.translation() = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
  transform.linear() =
    Eigen::Quaterniond(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z)
      .normalized()
      .toRotationMatrix();
  return transform;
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

Eigen::Vector3d pointToEigen(const geometry_msgs::msg::Point& point)
{
  return Eigen::Vector3d(point.x, point.y, point.z);
}

Eigen::Vector3d posePosition(const geometry_msgs::msg::Pose& pose)
{
  return Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
}

double pointLineError(const Eigen::Vector3d& point,
                      const Eigen::Vector3d& line_start,
                      const Eigen::Vector3d& line_end)
{
  const Eigen::Vector3d segment = line_end - line_start;
  const double length_squared = segment.squaredNorm();
  if (length_squared < 1e-12) {
    return (point - line_start).norm();
  }

  const double t = std::clamp((point - line_start).dot(segment) / length_squared, 0.0, 1.0);
  return (point - (line_start + t * segment)).norm();
}

bool setTrajectoryPointState(const moveit_msgs::msg::RobotTrajectory& trajectory,
                             std::size_t point_index,
                             const moveit::core::RobotState& fallback_state,
                             moveit::core::RobotState& output_state)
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

bool validateStateCollisionFree(const moveit::core::RobotState& state,
                                const planning_scene::PlanningSceneConstPtr& planning_scene,
                                const moveit::core::JointModelGroup* joint_model_group)
{
  if (planning_scene == nullptr || joint_model_group == nullptr) {
    return false;
  }

  return state.satisfiesBounds(joint_model_group) &&
         !planning_scene->isStateColliding(state, joint_model_group->getName(), false);
}

std::string describeStateValidityFailure(const moveit::core::RobotState& state,
                                         const planning_scene::PlanningSceneConstPtr& planning_scene,
                                         const moveit::core::JointModelGroup* joint_model_group)
{
  if (planning_scene == nullptr || joint_model_group == nullptr) {
    return "planning scene or joint group is unavailable";
  }
  if (!state.satisfiesBounds(joint_model_group)) {
    return "violates joint bounds";
  }

  collision_detection::CollisionRequest request;
  collision_detection::CollisionResult result;
  request.group_name = joint_model_group->getName();
  request.contacts = true;
  request.max_contacts = 4;
  request.max_contacts_per_pair = 1;
  planning_scene->checkCollision(request, result, state);
  if (!result.collision) {
    return {};
  }

  std::ostringstream stream;
  stream << "in collision";
  if (!result.contacts.empty()) {
    stream << " (";
    std::size_t shown = 0;
    for (const auto& contact_entry : result.contacts) {
      if (shown > 0) {
        stream << ", ";
      }
      stream << contact_entry.first.first << " vs " << contact_entry.first.second;
      ++shown;
      if (shown >= 3) {
        break;
      }
    }
    stream << ")";
  }
  return stream.str();
}

moveit_msgs::msg::RobotTrajectory assembleStateTrajectory(
  const std::vector<moveit::core::RobotState>& states,
  const WeldPlannerConfig& config,
  const moveit::core::RobotModelConstPtr& robot_model)
{
  std::vector<IKCandidate> chain;
  chain.reserve(states.size());
  for (const auto& state : states) {
    chain.emplace_back(state);
  }

  TrajectoryAssembler assembler(config, robot_model);
  return assembler.assembleRobotTrajectory(chain);
}

double jointSequenceLength(const std::vector<moveit::core::RobotState>& states,
                           const moveit::core::JointModelGroup* joint_model_group)
{
  if (joint_model_group == nullptr || states.size() < 2) {
    return 0.0;
  }

  double cost = 0.0;
  for (std::size_t index = 1; index < states.size(); ++index) {
    cost += states[index - 1].distance(states[index], joint_model_group);
  }
  return cost;
}

bool validateRobotTrajectory(const moveit_msgs::msg::RobotTrajectory& trajectory,
                             const moveit::core::RobotState& start_state,
                             const planning_scene::PlanningSceneConstPtr& planning_scene,
                             const moveit::core::JointModelGroup* joint_model_group,
                             const WeldPlannerConfig& config,
                             const geometry_msgs::msg::Point* weld_line_start,
                             const geometry_msgs::msg::Point* weld_line_end,
                             std::string* failure_reason)
{
  if (trajectory.joint_trajectory.points.empty()) {
    if (failure_reason != nullptr) {
      *failure_reason = "trajectory is empty";
    }
    return false;
  }

  if (!validateStateCollisionFree(start_state, planning_scene, joint_model_group)) {
    if (failure_reason != nullptr) {
      *failure_reason = "start state is in collision or violates bounds";
    }
    return false;
  }

  const bool enforce_tcp_line = weld_line_start != nullptr && weld_line_end != nullptr;
  const Eigen::Vector3d line_start = enforce_tcp_line ? pointToEigen(*weld_line_start) : Eigen::Vector3d::Zero();
  const Eigen::Vector3d line_end = enforce_tcp_line ? pointToEigen(*weld_line_end) : Eigen::Vector3d::Zero();

  moveit::core::RobotState previous_state(start_state);
  std::vector<double> previous_values;
  previous_state.copyJointGroupPositions(joint_model_group, previous_values);

  for (std::size_t point_index = 0; point_index < trajectory.joint_trajectory.points.size(); ++point_index) {
    moveit::core::RobotState target_state(start_state);
    if (!setTrajectoryPointState(trajectory, point_index, start_state, target_state)) {
      if (failure_reason != nullptr) {
        *failure_reason = "trajectory point has inconsistent joint names/positions";
      }
      return false;
    }

    std::vector<double> target_values;
    target_state.copyJointGroupPositions(joint_model_group, target_values);
    if (target_values.size() != previous_values.size()) {
      if (failure_reason != nullptr) {
        *failure_reason = "trajectory point does not cover the planning group consistently";
      }
      return false;
    }

    const double joint_distance = previous_state.distance(target_state, joint_model_group);
    const std::size_t interpolation_steps = static_cast<std::size_t>(
      std::max(1.0, std::ceil(joint_distance / std::max(0.01, config.max_joint_interpolation_step))));

    for (std::size_t step = 1; step <= interpolation_steps; ++step) {
      const double t = static_cast<double>(step) / static_cast<double>(interpolation_steps);
      std::vector<double> values(previous_values.size(), 0.0);
      for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = previous_values[index] + (target_values[index] - previous_values[index]) * t;
      }

      moveit::core::RobotState checked_state(previous_state);
      checked_state.setJointGroupPositions(joint_model_group, values);
      checked_state.update();

      if (!validateStateCollisionFree(checked_state, planning_scene, joint_model_group)) {
        if (failure_reason != nullptr) {
          std::ostringstream stream;
          stream << "collision/bounds failure between trajectory point " << point_index
                 << " and interpolation step " << step << "/" << interpolation_steps;
          *failure_reason = stream.str();
        }
        return false;
      }

      if (enforce_tcp_line) {
        const auto actual_pose = poseFromTransform(checked_state.getGlobalLinkTransform(config.end_effector_link));
        const double tcp_error = pointLineError(posePosition(actual_pose), line_start, line_end);
        if (tcp_error > config.max_tcp_line_error) {
          if (failure_reason != nullptr) {
            std::ostringstream stream;
            stream << "TCP line error " << tcp_error << " exceeds " << config.max_tcp_line_error
                   << " near trajectory point " << point_index;
            *failure_reason = stream.str();
          }
          return false;
        }
      }
    }

    previous_state = target_state;
    previous_values = std::move(target_values);
  }

  return true;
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
  const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
  const std::vector<geometry_msgs::msg::Pose>* task_poses) const
{
  WeldPlanResult best_result;
  moveit::core::robotStateToRobotStateMsg(start_state, best_result.start_state);

  const auto points = cleanedPoints(raw_points);
  if (points.size() < 2) {
    best_result.report.strategy = "input";
    best_result.report.failure_reason = "At least two distinct weld points are required.";
    return best_result;
  }

  if (config_.enable_parallel_cartesian_segments) {
    WeldPlanResult cartesian_result;
    moveit::core::robotStateToRobotStateMsg(start_state, cartesian_result.start_state);
    if (tryParallelCartesianSegments(points, start_state, planning_scene, move_group, task_poses, cartesian_result)) {
      cartesian_result.success = true;
      cartesian_result.report.success = true;
      return cartesian_result;
    }
    best_result.report = cartesian_result.report;
    if (!config_.enable_legacy_fallback_after_parallel) {
      return best_result;
    }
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

bool WeldStrategyPlanner::tryParallelCartesianSegments(
  const std::vector<geometry_msgs::msg::Point>& points,
  const moveit::core::RobotState& start_state,
  const planning_scene::PlanningSceneConstPtr& planning_scene,
  const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
  const std::vector<geometry_msgs::msg::Pose>* task_poses,
  WeldPlanResult& result) const
{
  result.report.strategy = "Parallel Cartesian weld segments + OMPL links";
  if (points.size() < 2) {
    result.report.failure_reason = "At least two points are required.";
    return false;
  }
  if (planning_scene == nullptr || joint_model_group_ == nullptr || robot_model_ == nullptr) {
    result.report.failure_reason = "PlanningScene, RobotModel, or JointModelGroup is not ready.";
    return false;
  }

  const auto* link_model = robot_model_->getLinkModel(config_.end_effector_link);
  if (link_model == nullptr) {
    result.report.failure_reason = "End-effector link '" + config_.end_effector_link + "' does not exist.";
    return false;
  }

  struct SegmentCandidate
  {
    std::shared_ptr<moveit::core::RobotState> start_state;
    std::shared_ptr<moveit::core::RobotState> end_state;
    moveit_msgs::msg::RobotTrajectory trajectory;
    double cost{ 0.0 };
    std::size_t pose_index{ 0 };
    double fraction{ 0.0 };
  };

  struct SegmentResult
  {
    bool success{ false };
    std::size_t segment_index{ 0 };
    std::vector<SegmentCandidate> candidates;
    std::string failure_reason;
    std::size_t pose_candidates{ 0 };
    std::size_t start_pose_candidates{ 0 };
    std::size_t end_pose_candidates{ 0 };
    std::size_t raw_ik_successes{ 0 };
    std::size_t ik_successes{ 0 };
    std::size_t start_bounds_rejections{ 0 };
    std::size_t start_collision_rejections{ 0 };
    std::size_t duplicate_start_rejections{ 0 };
    std::size_t cartesian_attempts{ 0 };
    std::size_t cartesian_successes{ 0 };
    std::size_t cartesian_fraction_failures{ 0 };
    std::size_t cartesian_empty_failures{ 0 };
    std::size_t cartesian_endpoint_failures{ 0 };
    std::size_t cartesian_validation_failures{ 0 };
    std::size_t graph_fallback_attempts{ 0 };
    std::size_t graph_fallback_successes{ 0 };
  };

  struct PosePair
  {
    std::size_t start_index{ 0 };
    std::size_t end_index{ 0 };
    double score{ 0.0 };
  };

  const std::size_t segment_count = points.size() - 1;
  const std::size_t pose_attempt_limit =
    static_cast<std::size_t>(std::max(1, config_.max_cartesian_segment_pose_attempts));
  const std::size_t solution_limit =
    static_cast<std::size_t>(std::max(1, config_.max_cartesian_segment_solutions));
  const std::size_t beam_width =
    static_cast<std::size_t>(std::max(1, config_.cartesian_connection_beam_width));
  const double min_fraction = std::clamp(config_.cartesian_min_fraction, 0.0, 1.0);
  const bool use_task_poses = task_poses != nullptr && task_poses->size() == points.size();

  auto make_task_pose_candidates =
    [&](std::size_t point_index) -> std::vector<PoseCandidate> {
    std::vector<PoseCandidate> candidates;
    if (!use_task_poses) {
      return candidates;
    }

    const auto roll_samples = config_.roll_samples.empty() ? std::vector<double>{ 0.0 } : config_.roll_samples;
    const auto work_samples =
      config_.work_angle_samples.empty() ? std::vector<double>{ 0.0 } : config_.work_angle_samples;
    const auto travel_samples =
      config_.travel_angle_samples.empty() ? std::vector<double>{ 0.0 } : config_.travel_angle_samples;

    const auto& task_pose = (*task_poses)[point_index];
    Eigen::Quaterniond base_orientation(
      task_pose.orientation.w,
      task_pose.orientation.x,
      task_pose.orientation.y,
      task_pose.orientation.z);
    if (!std::isfinite(base_orientation.norm()) || base_orientation.norm() < 1e-9) {
      base_orientation = Eigen::Quaterniond::Identity();
    } else {
      base_orientation.normalize();
    }
    candidates.reserve(roll_samples.size() * work_samples.size() * travel_samples.size());
    for (double roll : roll_samples) {
      for (double work_angle : work_samples) {
        for (double travel_angle : travel_samples) {
          const Eigen::Quaterniond perturbation =
            Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()) *
            Eigen::AngleAxisd(work_angle, Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(travel_angle, Eigen::Vector3d::UnitZ());
          const Eigen::Quaterniond orientation = (base_orientation * perturbation).normalized();

          PoseCandidate candidate;
          candidate.pose.position = points[point_index];
          candidate.pose.orientation.x = orientation.x();
          candidate.pose.orientation.y = orientation.y();
          candidate.pose.orientation.z = orientation.z();
          candidate.pose.orientation.w = orientation.w();
          candidate.roll = roll;
          candidate.work_angle = work_angle;
          candidate.travel_angle = travel_angle;
          candidate.score = std::abs(roll) * 0.05 + std::abs(work_angle) + std::abs(travel_angle);
          candidates.push_back(candidate);
        }
      }
    }

    std::sort(candidates.begin(), candidates.end(), [](const PoseCandidate& lhs, const PoseCandidate& rhs) {
      return lhs.score < rhs.score;
    });
    return candidates;
  };

  std::mutex planning_scene_mutex;

  auto solve_segment = [&](std::size_t segment_index) {
    SegmentResult output;
    output.segment_index = segment_index;

    WeldPoseSampler sampler(config_);
    const WeldSample start_sample =
      makePointSample(points[segment_index], points[segment_index], points[segment_index + 1], segment_index);
    const WeldSample end_sample =
      makePointSample(points[segment_index + 1], points[segment_index], points[segment_index + 1], segment_index);

    auto build_pose_candidates = [&](std::size_t point_index, const WeldSample& sample) {
      std::vector<PoseCandidate> candidates;
      if (use_task_poses) {
        auto task_candidates = make_task_pose_candidates(point_index);
        candidates.insert(
          candidates.end(),
          std::make_move_iterator(task_candidates.begin()),
          std::make_move_iterator(task_candidates.end()));
      }

      auto sampled_candidates = sampler.generatePoseCandidates(sample);
      candidates.insert(
        candidates.end(),
        std::make_move_iterator(sampled_candidates.begin()),
        std::make_move_iterator(sampled_candidates.end()));

      std::sort(candidates.begin(), candidates.end(), [](const PoseCandidate& lhs, const PoseCandidate& rhs) {
        return lhs.score < rhs.score;
      });
      return candidates;
    };

    auto start_pose_candidates = build_pose_candidates(segment_index, start_sample);
    auto end_pose_candidates = build_pose_candidates(segment_index + 1, end_sample);
    output.start_pose_candidates = start_pose_candidates.size();
    output.end_pose_candidates = end_pose_candidates.size();
    if (start_pose_candidates.empty() || end_pose_candidates.empty()) {
      output.failure_reason = "No pose candidates for Cartesian segment " + std::to_string(segment_index) + ".";
      return output;
    }

    const std::size_t per_side_limit =
      std::min<std::size_t>(
        std::max<std::size_t>(16, pose_attempt_limit * 2),
        std::max(start_pose_candidates.size(), end_pose_candidates.size()));
    const std::size_t start_search_count = std::min(start_pose_candidates.size(), per_side_limit);
    const std::size_t end_search_count = std::min(end_pose_candidates.size(), per_side_limit);
    std::vector<PosePair> pose_pairs;
    pose_pairs.reserve(start_search_count * end_search_count);
    for (std::size_t start_index = 0; start_index < start_search_count; ++start_index) {
      for (std::size_t end_index = 0; end_index < end_search_count; ++end_index) {
        pose_pairs.push_back(PosePair{
          start_index,
          end_index,
          start_pose_candidates[start_index].score + end_pose_candidates[end_index].score });
      }
    }
    std::sort(pose_pairs.begin(), pose_pairs.end(), [](const PosePair& lhs, const PosePair& rhs) {
      return lhs.score < rhs.score;
    });
    if (pose_pairs.size() > pose_attempt_limit) {
      std::vector<PosePair> selected_pairs;
      selected_pairs.reserve(pose_attempt_limit);
      const std::size_t preferred_count = std::max<std::size_t>(1, pose_attempt_limit * 2 / 3);
      const std::size_t top_count = std::min(preferred_count, pose_pairs.size());
      selected_pairs.insert(selected_pairs.end(), pose_pairs.begin(), pose_pairs.begin() + top_count);

      const std::size_t remaining_slots = pose_attempt_limit - selected_pairs.size();
      const std::size_t remaining_pairs = pose_pairs.size() - top_count;
      for (std::size_t slot = 0; slot < remaining_slots && remaining_pairs > 0; ++slot) {
        const std::size_t offset = ((slot + 1) * remaining_pairs) / (remaining_slots + 1);
        const std::size_t index = std::min(top_count + offset, pose_pairs.size() - 1);
        selected_pairs.push_back(pose_pairs[index]);
      }
      pose_pairs = std::move(selected_pairs);
    }
    output.pose_candidates = pose_pairs.size();

    const moveit::core::MaxEEFStep max_step(std::max(0.001, config_.tcp_sample_step));
    moveit::core::CartesianPrecision precision;
    precision.translational = std::clamp(config_.max_tcp_line_error * 0.5, 0.0005, 0.003);
    precision.rotational = std::clamp(config_.max_orientation_error * 0.1, 0.002, 0.03);
    precision.max_resolution = 0.01;
    const std::size_t graph_fallback_limit =
      static_cast<std::size_t>(std::max(0, config_.max_graph_fallback_attempts_per_segment));

    auto interpolate_pose = [](const geometry_msgs::msg::Pose& start_pose,
                               const geometry_msgs::msg::Pose& end_pose,
                               double ratio) {
      geometry_msgs::msg::Pose pose;
      pose.position.x = start_pose.position.x + (end_pose.position.x - start_pose.position.x) * ratio;
      pose.position.y = start_pose.position.y + (end_pose.position.y - start_pose.position.y) * ratio;
      pose.position.z = start_pose.position.z + (end_pose.position.z - start_pose.position.z) * ratio;

      const Eigen::Quaterniond start_orientation(
        start_pose.orientation.w, start_pose.orientation.x, start_pose.orientation.y, start_pose.orientation.z);
      const Eigen::Quaterniond end_orientation(
        end_pose.orientation.w, end_pose.orientation.x, end_pose.orientation.y, end_pose.orientation.z);
      const Eigen::Quaterniond orientation =
        start_orientation.normalized().slerp(ratio, end_orientation.normalized()).normalized();
      pose.orientation.x = orientation.x();
      pose.orientation.y = orientation.y();
      pose.orientation.z = orientation.z();
      pose.orientation.w = orientation.w();
      return pose;
    };

    auto try_graph_cartesian_segment =
      [&](const PoseCandidate& start_pose,
          const PoseCandidate& end_pose,
          const moveit::core::RobotState& start_ik_state,
          std::size_t pose_index,
          SegmentCandidate& candidate,
          std::string& failure_reason) {
        std::lock_guard<std::mutex> graph_lock(planning_scene_mutex);
        const double segment_length = pointDistance(points[segment_index], points[segment_index + 1]);
        const double graph_step = std::max(0.02, config_.tcp_sample_step * 2.0);
        const std::size_t intervals = static_cast<std::size_t>(
          std::clamp(
            std::ceil(segment_length / graph_step),
            1.0,
            static_cast<double>(std::max(1, config_.graph_fallback_max_intervals))));

        std::vector<WeldSample> graph_samples;
        std::vector<std::vector<IKCandidate>> layers;
        graph_samples.reserve(intervals + 1);
        layers.reserve(intervals + 1);

        WeldPlannerConfig graph_config = config_;
        graph_config.ik_attempts_per_pose = std::max(config_.ik_attempts_per_pose, 8);
        graph_config.max_candidates_per_layer = std::max(config_.max_candidates_per_layer, 8);

        IKCandidateGenerator generator(graph_config, planning_scene, joint_model_group_);
        StateValidityChecker validity_checker(graph_config, planning_scene, joint_model_group_);

        auto select_pose_candidates = [](std::vector<PoseCandidate> candidates, std::size_t limit) {
          std::sort(candidates.begin(), candidates.end(), [](const PoseCandidate& lhs, const PoseCandidate& rhs) {
            return lhs.score < rhs.score;
          });
          if (candidates.size() <= limit) {
            return candidates;
          }

          std::vector<PoseCandidate> selected;
          selected.reserve(limit);
          const std::size_t preferred_count = std::max<std::size_t>(1, limit * 2 / 3);
          const std::size_t top_count = std::min(preferred_count, candidates.size());
          selected.insert(selected.end(), candidates.begin(), candidates.begin() + top_count);

          const std::size_t remaining_slots = limit - selected.size();
          const std::size_t remaining_candidates = candidates.size() - top_count;
          for (std::size_t slot = 0; slot < remaining_slots && remaining_candidates > 0; ++slot) {
            const std::size_t offset = ((slot + 1) * remaining_candidates) / (remaining_slots + 1);
            const std::size_t index = std::min(top_count + offset, candidates.size() - 1);
            selected.push_back(candidates[index]);
          }
          return selected;
        };

        auto make_orientation_family =
          [&](const geometry_msgs::msg::Pose& base_pose, double base_score) {
            const auto roll_samples = config_.roll_samples.empty() ? std::vector<double>{ 0.0 } : config_.roll_samples;
            const auto work_samples =
              config_.work_angle_samples.empty() ? std::vector<double>{ 0.0 } : config_.work_angle_samples;
            const auto travel_samples =
              config_.travel_angle_samples.empty() ? std::vector<double>{ 0.0 } : config_.travel_angle_samples;

            const Eigen::Quaterniond base_orientation(
              base_pose.orientation.w,
              base_pose.orientation.x,
              base_pose.orientation.y,
              base_pose.orientation.z);
            std::vector<PoseCandidate> candidates;
            candidates.reserve(roll_samples.size() * work_samples.size() * travel_samples.size());
            for (double roll : roll_samples) {
              for (double work_angle : work_samples) {
                for (double travel_angle : travel_samples) {
                  const Eigen::Quaterniond perturbation =
                    Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()) *
                    Eigen::AngleAxisd(work_angle, Eigen::Vector3d::UnitY()) *
                    Eigen::AngleAxisd(travel_angle, Eigen::Vector3d::UnitZ());
                  const Eigen::Quaterniond orientation =
                    (base_orientation.normalized() * perturbation).normalized();

                  PoseCandidate candidate;
                  candidate.pose = base_pose;
                  candidate.pose.orientation.x = orientation.x();
                  candidate.pose.orientation.y = orientation.y();
                  candidate.pose.orientation.z = orientation.z();
                  candidate.pose.orientation.w = orientation.w();
                  candidate.roll = roll;
                  candidate.work_angle = work_angle;
                  candidate.travel_angle = travel_angle;
                  candidate.score = base_score + std::abs(roll) * 0.05 +
                                    std::abs(work_angle) + std::abs(travel_angle);
                  candidates.push_back(candidate);
                }
              }
            }
            return select_pose_candidates(
              std::move(candidates),
              static_cast<std::size_t>(std::max(1, config_.graph_fallback_max_pose_candidates)));
          };

        for (std::size_t layer_index = 0; layer_index <= intervals; ++layer_index) {
          const double ratio = static_cast<double>(layer_index) / static_cast<double>(intervals);
          const auto pose = interpolate_pose(start_pose.pose, end_pose.pose, ratio);

          WeldSample sample;
          sample.point = pose.position;
          sample.segment_start = points[segment_index];
          sample.segment_end = points[segment_index + 1];
          sample.source_segment = segment_index;
          graph_samples.push_back(sample);

          std::vector<IKCandidate> layer_candidates;
          if (layer_index == 0) {
            IKCandidate seed_candidate(start_ik_state);
            seed_candidate.target_pose = pose;
            seed_candidate.layer_index = layer_index;
            seed_candidate.pose_index = pose_index;
            seed_candidate.score = start_pose.score;
            layer_candidates.push_back(seed_candidate);
          } else {
            const double layer_score = start_pose.score * (1.0 - ratio) + end_pose.score * ratio;
            const auto pose_candidates = make_orientation_family(pose, layer_score);
            layer_candidates = generator.generateIKCandidates(pose_candidates, start_ik_state, layer_index);
          }

          if (layer_candidates.empty()) {
            failure_reason =
              "graph fallback found no IK candidates at layer " + std::to_string(layer_index) +
              " after trying orientation family.";
            return false;
          }
          layers.push_back(std::move(layer_candidates));
        }

        LayeredGraphPlanner graph_planner(graph_config);
        const auto graph_result = graph_planner.solveLayeredGraph(layers, graph_samples, validity_checker);
        if (!graph_result.success) {
          failure_reason = "graph fallback failed: " + graph_result.failure_reason;
          return false;
        }

        std::vector<moveit::core::RobotState> trajectory_states;
        trajectory_states.reserve(graph_result.chain.size());
        for (const auto& graph_candidate : graph_result.chain) {
          trajectory_states.push_back(graph_candidate.state);
        }
        if (trajectory_states.size() < 2) {
          failure_reason = "graph fallback produced too few trajectory states.";
          return false;
        }

        auto trajectory = assembleStateTrajectory(trajectory_states, config_, robot_model_);
        std::string validation_failure;
        if (!validateRobotTrajectory(
              trajectory,
              trajectory_states.front(),
              planning_scene,
              joint_model_group_,
              config_,
              &points[segment_index],
              &points[segment_index + 1],
              &validation_failure)) {
          failure_reason = "graph fallback rejected by final validation: " + validation_failure + ".";
          return false;
        }

        candidate.start_state = std::make_shared<moveit::core::RobotState>(trajectory_states.front());
        candidate.end_state = std::make_shared<moveit::core::RobotState>(trajectory_states.back());
        candidate.trajectory = std::move(trajectory);
        candidate.pose_index = pose_index;
        candidate.fraction = 1.0;
        candidate.cost = start_pose.score + end_pose.score +
                         jointSequenceLength(trajectory_states, joint_model_group_) +
                         start_state.distance(trajectory_states.front(), joint_model_group_) * 0.05;
        return true;
      };

    std::string last_start_failure;
    std::string last_cartesian_failure;
    std::string last_graph_failure;
    for (std::size_t pose_index = 0; pose_index < pose_pairs.size(); ++pose_index) {
      const auto& pose_pair = pose_pairs[pose_index];
      const auto& start_pose = start_pose_candidates[pose_pair.start_index];
      const auto& end_pose = end_pose_candidates[pose_pair.end_index];
      for (int ik_attempt = 0; ik_attempt < std::max(1, config_.ik_attempts_per_pose); ++ik_attempt) {
        moveit::core::RobotState ik_state(start_state);
        if (ik_attempt > 0) {
          if (ik_attempt % 3 == 0) {
            ik_state.setToRandomPositions(joint_model_group_);
          } else if (ik_attempt % 3 == 1) {
            ik_state.setToRandomPositionsNearBy(joint_model_group_, start_state, config_.random_seed_distance);
          } else {
            ik_state.setToRandomPositionsNearBy(joint_model_group_, start_state, config_.random_seed_distance * 2.0);
          }
          ik_state.update();
        }

        const bool found_ik = ik_state.setFromIK(
          joint_model_group_,
          start_pose.pose,
          config_.end_effector_link,
          config_.ik_timeout);
        if (!found_ik) {
          last_start_failure = "Raw IK failed at segment start.";
          continue;
        }
        ++output.raw_ik_successes;
        ik_state.update();

        {
          std::lock_guard<std::mutex> lock(planning_scene_mutex);
          const auto validity_failure =
            describeStateValidityFailure(ik_state, planning_scene, joint_model_group_);
          if (!validity_failure.empty()) {
            if (!ik_state.satisfiesBounds(joint_model_group_)) {
              ++output.start_bounds_rejections;
            } else {
              ++output.start_collision_rejections;
            }
            last_start_failure = "Start IK rejected: " + validity_failure + ".";
            continue;
          }
        }
        ++output.ik_successes;

        const bool duplicate_start = std::any_of(
          output.candidates.begin(), output.candidates.end(), [&](const SegmentCandidate& candidate) {
            return candidate.start_state &&
                   candidate.start_state->distance(ik_state, joint_model_group_) < 0.02;
          });
        if (duplicate_start) {
          ++output.duplicate_start_rejections;
          continue;
        }

        ++output.cartesian_attempts;
        std::vector<moveit::core::RobotStatePtr> cartesian_states;
        std::string cartesian_validity_failure;
        auto cartesian_validity_callback =
          [&](moveit::core::RobotState* robot_state,
              const moveit::core::JointModelGroup* group,
              const double* joint_group_variable_values) {
          if (robot_state == nullptr || group == nullptr || joint_group_variable_values == nullptr) {
            cartesian_validity_failure = "Cartesian validity callback received an invalid state.";
            return false;
          }
          robot_state->setJointGroupPositions(group, joint_group_variable_values);
          robot_state->update();
          std::lock_guard<std::mutex> lock(planning_scene_mutex);
          cartesian_validity_failure = describeStateValidityFailure(*robot_state, planning_scene, group);
          return cartesian_validity_failure.empty();
        };
        auto fraction = moveit::core::CartesianInterpolator::computeCartesianPath(
          &ik_state,
          joint_model_group_,
          cartesian_states,
          link_model,
          transformFromPose(end_pose.pose),
          true,
          max_step,
          precision,
          cartesian_validity_callback,
          kinematics::KinematicsQueryOptions());
        const double fraction_value = static_cast<double>(fraction);
        if (fraction_value < min_fraction || cartesian_states.empty()) {
          std::ostringstream stream;
          stream << "Cartesian fraction " << fraction_value << " below required " << min_fraction << ".";
          if (!cartesian_validity_failure.empty()) {
            stream << " Last validity failure: " << cartesian_validity_failure << ".";
          }
          last_cartesian_failure = stream.str();
          ++output.cartesian_fraction_failures;
          if (output.graph_fallback_attempts < graph_fallback_limit) {
            ++output.graph_fallback_attempts;
            SegmentCandidate graph_candidate;
            std::string graph_failure;
            if (try_graph_cartesian_segment(
                  start_pose, end_pose, ik_state, pose_index, graph_candidate, graph_failure)) {
              output.candidates.push_back(std::move(graph_candidate));
              ++output.graph_fallback_successes;
              ++output.cartesian_successes;
              if (output.candidates.size() >= solution_limit) {
                break;
              }
            } else {
              last_graph_failure = graph_failure;
            }
          }
          continue;
        }

        std::vector<moveit::core::RobotState> trajectory_states;
        trajectory_states.reserve(cartesian_states.size() + 1);
        trajectory_states.push_back(ik_state);
        for (const auto& state : cartesian_states) {
          if (state) {
            trajectory_states.push_back(*state);
          }
        }
        if (trajectory_states.size() < 2) {
          last_cartesian_failure = "Cartesian interpolation produced no motion states.";
          ++output.cartesian_empty_failures;
          continue;
        }

        const auto reached_pose = currentEndEffectorPose(trajectory_states.back(), config_.end_effector_link);
        if (!poseIsClose(
              reached_pose,
              end_pose.pose,
              std::max(0.003, config_.max_tcp_line_error * 2.0),
              std::max(0.03, config_.max_orientation_error))) {
          last_cartesian_failure = "Cartesian path endpoint is not close enough to the requested segment end pose.";
          ++output.cartesian_endpoint_failures;
          continue;
        }

        auto trajectory = assembleStateTrajectory(trajectory_states, config_, robot_model_);
        if (trajectory.joint_trajectory.points.empty()) {
          last_cartesian_failure = "Cartesian segment trajectory is empty after assembly.";
          ++output.cartesian_empty_failures;
          continue;
        }

        std::string validation_failure;
        {
          std::lock_guard<std::mutex> lock(planning_scene_mutex);
          if (!validateRobotTrajectory(
                trajectory,
                trajectory_states.front(),
                planning_scene,
                joint_model_group_,
                config_,
                &points[segment_index],
                &points[segment_index + 1],
                &validation_failure)) {
            last_cartesian_failure = "Cartesian segment rejected by final validation: " + validation_failure + ".";
            ++output.cartesian_validation_failures;
            continue;
          }
        }

        SegmentCandidate candidate;
        candidate.start_state = std::make_shared<moveit::core::RobotState>(trajectory_states.front());
        candidate.end_state = std::make_shared<moveit::core::RobotState>(trajectory_states.back());
        candidate.trajectory = std::move(trajectory);
        candidate.pose_index = pose_index;
        candidate.fraction = fraction_value;
        candidate.cost = start_pose.score + end_pose.score +
                         jointSequenceLength(trajectory_states, joint_model_group_) +
                         start_state.distance(trajectory_states.front(), joint_model_group_) * 0.05;
        output.candidates.push_back(std::move(candidate));
        ++output.cartesian_successes;

        if (output.candidates.size() >= solution_limit) {
          break;
        }
      }
      if (output.candidates.size() >= solution_limit) {
        break;
      }
    }

    std::sort(output.candidates.begin(), output.candidates.end(), [](const auto& lhs, const auto& rhs) {
      return lhs.cost < rhs.cost;
    });
    if (output.candidates.size() > solution_limit) {
      output.candidates.erase(output.candidates.begin() + static_cast<std::ptrdiff_t>(solution_limit),
                              output.candidates.end());
    }

    output.success = !output.candidates.empty();
    if (!output.success) {
      std::ostringstream stream;
      stream << "No perfect Cartesian solution for segment " << segment_index
             << ". pose_pairs=" << output.pose_candidates
             << ", start_pose_candidates=" << output.start_pose_candidates
             << ", end_pose_candidates=" << output.end_pose_candidates
             << ", raw_ik_successes=" << output.raw_ik_successes
             << ", collision_free_start_ik=" << output.ik_successes
             << ", start_bounds_rejections=" << output.start_bounds_rejections
             << ", start_collision_rejections=" << output.start_collision_rejections
             << ", duplicate_start_rejections=" << output.duplicate_start_rejections
             << ", cartesian_successes=" << output.cartesian_successes << "/" << output.cartesian_attempts
             << ", cartesian_fraction_failures=" << output.cartesian_fraction_failures
             << ", cartesian_empty_failures=" << output.cartesian_empty_failures
             << ", cartesian_endpoint_failures=" << output.cartesian_endpoint_failures
             << ", cartesian_validation_failures=" << output.cartesian_validation_failures
             << ", graph_fallback_successes=" << output.graph_fallback_successes << "/"
             << output.graph_fallback_attempts;
      if (!last_start_failure.empty()) {
        stream << ". Last start failure: " << last_start_failure;
      }
      if (!last_cartesian_failure.empty()) {
        stream << ". Last Cartesian failure: " << last_cartesian_failure;
      }
      if (!last_graph_failure.empty()) {
        stream << ". Last graph fallback failure: " << last_graph_failure;
      }
      output.failure_reason = stream.str();
    }
    return output;
  };

  std::vector<SegmentResult> segment_results(segment_count);
  if (config_.ordered_segment_search) {
    for (std::size_t segment_index = 0; segment_index < segment_count; ++segment_index) {
      segment_results[segment_index] = solve_segment(segment_index);
      result.report.candidate_counts.push_back(segment_results[segment_index].candidates.size());
      if (!segment_results[segment_index].success) {
        result.report.failed_segment = segment_results[segment_index].segment_index;
        result.report.failure_reason = segment_results[segment_index].failure_reason;
        return false;
      }
    }
  } else {
    std::atomic_size_t next_segment{ 0 };
    const std::size_t worker_count = std::min<std::size_t>(
      segment_count,
      static_cast<std::size_t>(std::max(1, config_.parallel_cartesian_threads)));
    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (std::size_t worker = 0; worker < worker_count; ++worker) {
      workers.emplace_back([&]() {
        while (true) {
          const std::size_t segment_index = next_segment.fetch_add(1);
          if (segment_index >= segment_count) {
            break;
          }
          segment_results[segment_index] = solve_segment(segment_index);
        }
      });
    }
    for (auto& worker : workers) {
      worker.join();
    }

    result.report.candidate_counts.reserve(segment_count);
    for (const auto& segment_result : segment_results) {
      result.report.candidate_counts.push_back(segment_result.candidates.size());
      if (!segment_result.success) {
        result.report.failed_segment = segment_result.segment_index;
        result.report.failure_reason = segment_result.failure_reason;
        return false;
      }
    }
  }

  auto append_if_nonempty = [](std::vector<moveit_msgs::msg::RobotTrajectory>& trajectories,
                              const moveit_msgs::msg::RobotTrajectory& trajectory) {
    if (!trajectory.joint_trajectory.points.empty()) {
      trajectories.push_back(trajectory);
    }
  };

  auto plan_connection = [&](const moveit::core::RobotState& from_state,
                             const moveit::core::RobotState& to_state,
                             moveit_msgs::msg::RobotTrajectory& trajectory,
                             std::string& failure_reason) {
    trajectory = moveit_msgs::msg::RobotTrajectory();
    if (from_state.distance(to_state, joint_model_group_) < 1e-3) {
      return true;
    }

    const std::vector<moveit::core::RobotState> direct_states{ from_state, to_state };
    auto direct_trajectory = assembleStateTrajectory(direct_states, config_, robot_model_);
    std::string validation_failure;
    if (!direct_trajectory.joint_trajectory.points.empty() &&
        validateRobotTrajectory(
          direct_trajectory,
          from_state,
          planning_scene,
          joint_model_group_,
          config_,
          nullptr,
          nullptr,
          &validation_failure)) {
      trajectory = std::move(direct_trajectory);
      return true;
    }

    moveit::core::RobotState reached_state(from_state);
    if (planFreeMoveToState(from_state, to_state, planning_scene, move_group, trajectory, reached_state)) {
      return true;
    }

    failure_reason = validation_failure.empty() ?
      "direct joint connection and OMPL connection both failed" :
      "direct joint connection failed validation (" + validation_failure + ") and OMPL connection failed";
    return false;
  };

  struct BeamState
  {
    std::vector<moveit_msgs::msg::RobotTrajectory> trajectories;
    std::shared_ptr<moveit::core::RobotState> end_state;
    double cost{ 0.0 };
  };

  std::vector<BeamState> beam;
  for (const auto& candidate : segment_results.front().candidates) {
    moveit_msgs::msg::RobotTrajectory approach_trajectory;
    std::string connection_failure;
    if (!plan_connection(start_state, *candidate.start_state, approach_trajectory, connection_failure)) {
      continue;
    }

    BeamState state;
    append_if_nonempty(state.trajectories, approach_trajectory);
    append_if_nonempty(state.trajectories, candidate.trajectory);
    state.end_state = candidate.end_state;
    state.cost = candidate.cost + start_state.distance(*candidate.start_state, joint_model_group_);
    beam.push_back(std::move(state));
  }

  if (beam.empty()) {
    result.report.failed_segment = 0;
    result.report.failure_reason =
      "Cartesian segment 0 is feasible, but no MoveIt connection from current state to its start state succeeded.";
    return false;
  }

  std::sort(beam.begin(), beam.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.cost < rhs.cost;
  });
  if (beam.size() > beam_width) {
    beam.erase(beam.begin() + static_cast<std::ptrdiff_t>(beam_width), beam.end());
  }

  for (std::size_t segment_index = 1; segment_index < segment_count; ++segment_index) {
    std::vector<BeamState> next_beam;
    std::string last_connection_failure;
    for (const auto& prefix : beam) {
      for (const auto& candidate : segment_results[segment_index].candidates) {
        moveit_msgs::msg::RobotTrajectory transfer_trajectory;
        std::string connection_failure;
        if (!plan_connection(*prefix.end_state, *candidate.start_state, transfer_trajectory, connection_failure)) {
          last_connection_failure = connection_failure;
          continue;
        }

        BeamState state;
        state.trajectories = prefix.trajectories;
        append_if_nonempty(state.trajectories, transfer_trajectory);
        append_if_nonempty(state.trajectories, candidate.trajectory);
        state.end_state = candidate.end_state;
        state.cost = prefix.cost + candidate.cost +
                     prefix.end_state->distance(*candidate.start_state, joint_model_group_);
        next_beam.push_back(std::move(state));
      }
    }

    if (next_beam.empty()) {
      result.report.failed_segment = segment_index;
      result.report.failure_reason = "Every Cartesian candidate for segment " + std::to_string(segment_index) +
                                     " was feasible alone, but all MoveIt links from the previous segment failed.";
      if (!last_connection_failure.empty()) {
        result.report.failure_reason += " Last link failure: " + last_connection_failure + ".";
      }
      return false;
    }

    std::sort(next_beam.begin(), next_beam.end(), [](const auto& lhs, const auto& rhs) {
      return lhs.cost < rhs.cost;
    });
    if (next_beam.size() > beam_width) {
      next_beam.erase(next_beam.begin() + static_cast<std::ptrdiff_t>(beam_width), next_beam.end());
    }
    beam = std::move(next_beam);
  }

  result.trajectories = std::move(beam.front().trajectories);
  result.report.success = true;
  result.success = true;
  return true;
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
    if (!planFreeMoveToState(start_state, ik_candidate.state, planning_scene, move_group, trajectory, end_state)) {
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
    if (!planFreeMoveToPose(start_state, pose_candidate.pose, planning_scene, move_group, trajectory, end_state)) {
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
  const planning_scene::PlanningSceneConstPtr& planning_scene,
  const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
  moveit_msgs::msg::RobotTrajectory& trajectory,
  moveit::core::RobotState& end_state) const
{
  if (move_group == nullptr || joint_model_group_ == nullptr || planning_scene == nullptr) {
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

      std::string validation_failure;
      if (!validateRobotTrajectory(
            plan.trajectory,
            start_state,
            planning_scene,
            joint_model_group_,
            config_,
            nullptr,
            nullptr,
            &validation_failure)) {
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
  const planning_scene::PlanningSceneConstPtr& planning_scene,
  const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
  moveit_msgs::msg::RobotTrajectory& trajectory,
  moveit::core::RobotState& end_state) const
{
  if (move_group == nullptr || joint_model_group_ == nullptr || planning_scene == nullptr) {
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

      std::string validation_failure;
      if (!validateRobotTrajectory(
            plan.trajectory,
            start_state,
            planning_scene,
            joint_model_group_,
            config_,
            nullptr,
            nullptr,
            &validation_failure)) {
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
  const WeldSample first_sample = makePointSample(points.front(), points.front(), points[1], 0);
  StateValidityChecker validity_checker(config_, planning_scene, joint_model_group_);
  if (!stateAtFirstSample(start_state, first_sample, config_) || !validity_checker.validateCandidate(start_state)) {
    result.report.failure_reason = "Sequential Pilz LIN requires the current state to be at a collision-free first weld point.";
    return false;
  }
  result.report.candidate_counts.push_back(1);

  moveit::core::RobotState current_state = start_state;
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
    std::string last_validation_failure;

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

      std::string validation_failure;
      if (!validateRobotTrajectory(
            plan.trajectory,
            current_state,
            planning_scene,
            joint_model_group_,
            config_,
            &points[segment_index],
            &points[segment_index + 1],
            &validation_failure)) {
        last_validation_failure = validation_failure;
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
      if (!last_validation_failure.empty()) {
        result.report.failure_reason += " Last rejected LIN trajectory: " + last_validation_failure + ".";
      }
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
  std::string validation_failure;
  if (!validateRobotTrajectory(
        trajectory,
        start_state,
        planning_scene,
        joint_model_group_,
        config_,
        nullptr,
        nullptr,
        &validation_failure)) {
    result.report.failure_reason = "Custom WeldLinearPlanner produced a colliding trajectory: " + validation_failure + ".";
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
  std::string validation_failure;
  if (!validateRobotTrajectory(
        trajectory,
        start_state,
        planning_scene,
        joint_model_group_,
        config_,
        nullptr,
        nullptr,
        &validation_failure)) {
    result.report.failure_reason = "Layered graph produced a colliding trajectory: " + validation_failure + ".";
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
      if (tryPlanRetreat(current_state, planning_scene, move_group, retreat_trajectory, retreat_state)) {
        result.trajectories.push_back(retreat_trajectory);
        current_state = retreat_state;
      }
    }
  }

  if (planned_segments == 0) {
    result.report.failure_reason = "Segmented fallback could not plan any weld segment.";
    return false;
  }

  if (result.report.segmented_breakpoints.empty()) {
    result.report.success = true;
    result.success = true;
    result.report.failure_reason.clear();
  } else {
    result.report.failure_reason = "Segmented fallback planned " + std::to_string(planned_segments) + " of " +
                                   std::to_string(points.size() - 1) + " weld segments; refusing partial weld plan.";
    result.report.success = false;
    result.success = false;
  }
  return result.report.success;
}

bool WeldStrategyPlanner::tryPlanRetreat(const moveit::core::RobotState& start_state,
                                         const planning_scene::PlanningSceneConstPtr& planning_scene,
                                         const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
                                         moveit_msgs::msg::RobotTrajectory& retreat_trajectory,
                                         moveit::core::RobotState& retreat_state) const
{
  if (move_group == nullptr || planning_scene == nullptr || joint_model_group_ == nullptr ||
      config_.fallback_retreat_distance <= 0.0) {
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
  std::string validation_failure;
  if (!validateRobotTrajectory(
        plan.trajectory,
        start_state,
        planning_scene,
        joint_model_group_,
        config_,
        nullptr,
        nullptr,
        &validation_failure)) {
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
