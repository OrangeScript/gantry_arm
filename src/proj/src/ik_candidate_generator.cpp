#include <proj/ik_candidate_generator.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Geometry>

namespace proj
{
namespace
{
constexpr double kTiny = 1e-9;

Eigen::Vector3d pointToVector(const geometry_msgs::msg::Point& point)
{
  return Eigen::Vector3d(point.x, point.y, point.z);
}

Eigen::Vector3d posePosition(const geometry_msgs::msg::Pose& pose)
{
  return Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
}

Eigen::Quaterniond poseQuaternion(const geometry_msgs::msg::Pose& pose)
{
  Eigen::Quaterniond quaternion(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
  return quaternion.normalized();
}

geometry_msgs::msg::Pose eigenToPose(const Eigen::Isometry3d& transform)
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

double angularDistance(const Eigen::Quaterniond& lhs, const Eigen::Quaterniond& rhs)
{
  return 2.0 * std::acos(std::clamp(std::abs(lhs.normalized().dot(rhs.normalized())), 0.0, 1.0));
}

double pointLineError(const Eigen::Vector3d& point, const Eigen::Vector3d& line_start, const Eigen::Vector3d& line_end)
{
  const Eigen::Vector3d segment = line_end - line_start;
  const double length_squared = segment.squaredNorm();
  if (length_squared < kTiny) {
    return (point - line_start).norm();
  }

  const double t = std::clamp((point - line_start).dot(segment) / length_squared, 0.0, 1.0);
  return (point - (line_start + t * segment)).norm();
}

double jointLimitPenalty(const moveit::core::RobotState& state,
                         const moveit::core::JointModelGroup* joint_model_group)
{
  double penalty = 0.0;
  const auto& model = state.getRobotModel();
  for (const auto& name : joint_model_group->getVariableNames()) {
    const auto& bounds = model->getVariableBounds(name);
    if (!bounds.position_bounded_) {
      continue;
    }

    const double range = bounds.max_position_ - bounds.min_position_;
    if (range < kTiny) {
      continue;
    }

    const double position = state.getVariablePosition(name);
    const double margin = std::min(position - bounds.min_position_, bounds.max_position_ - position) / range;
    penalty += 1.0 / (0.02 + std::max(0.0, margin));
  }
  return penalty;
}

bool isDistinct(const std::vector<IKCandidate>& candidates,
                const moveit::core::RobotState& state,
                const moveit::core::JointModelGroup* joint_model_group)
{
  return std::none_of(candidates.begin(), candidates.end(), [&](const IKCandidate& candidate) {
    return candidate.state.distance(state, joint_model_group) < 0.015;
  });
}
}  // namespace

IKCandidate::IKCandidate(const moveit::core::RobotState& robot_state)
  : state(robot_state)
{
}

StateValidityChecker::StateValidityChecker(const WeldPlannerConfig& config,
                                           const planning_scene::PlanningSceneConstPtr& planning_scene,
                                           const moveit::core::JointModelGroup* joint_model_group)
  : config_(config)
  , planning_scene_(planning_scene)
  , joint_model_group_(joint_model_group)
{
}

bool StateValidityChecker::validateCandidate(const moveit::core::RobotState& state) const
{
  if (joint_model_group_ == nullptr || planning_scene_ == nullptr) {
    return false;
  }

  if (!state.satisfiesBounds(joint_model_group_)) {
    return false;
  }

  return !planning_scene_->isStateColliding(state, joint_model_group_->getName(), false);
}

bool StateValidityChecker::validateEdge(const IKCandidate& from,
                                        const IKCandidate& to,
                                        const geometry_msgs::msg::Point& line_start,
                                        const geometry_msgs::msg::Point& line_end) const
{
  if (joint_model_group_ == nullptr) {
    return false;
  }

  const double joint_distance = from.state.distance(to.state, joint_model_group_);
  if (joint_distance > config_.max_edge_joint_distance) {
    return false;
  }

  const std::size_t steps =
    static_cast<std::size_t>(std::max(1.0, std::ceil(joint_distance / std::max(0.01, config_.max_joint_interpolation_step))));

  std::vector<double> from_values;
  std::vector<double> to_values;
  from.state.copyJointGroupPositions(joint_model_group_, from_values);
  to.state.copyJointGroupPositions(joint_model_group_, to_values);

  const Eigen::Vector3d segment_start = pointToVector(line_start);
  const Eigen::Vector3d segment_end = pointToVector(line_end);
  const Eigen::Quaterniond from_orientation = poseQuaternion(from.target_pose);
  const Eigen::Quaterniond to_orientation = poseQuaternion(to.target_pose);

  for (std::size_t step = 1; step <= steps; ++step) {
    const double t = static_cast<double>(step) / static_cast<double>(steps);
    std::vector<double> values(from_values.size(), 0.0);
    for (std::size_t index = 0; index < values.size(); ++index) {
      values[index] = from_values[index] + (to_values[index] - from_values[index]) * t;
    }

    moveit::core::RobotState state(from.state);
    state.setJointGroupPositions(joint_model_group_, values);
    state.update();
    if (!validateCandidate(state)) {
      return false;
    }

    const geometry_msgs::msg::Pose actual_pose =
      eigenToPose(state.getGlobalLinkTransform(config_.end_effector_link));
    if (pointLineError(posePosition(actual_pose), segment_start, segment_end) > config_.max_tcp_line_error) {
      return false;
    }

    const Eigen::Quaterniond expected_orientation = from_orientation.slerp(t, to_orientation);
    if (angularDistance(poseQuaternion(actual_pose), expected_orientation) > config_.max_orientation_error) {
      return false;
    }
  }

  return true;
}

IKCandidateGenerator::IKCandidateGenerator(const WeldPlannerConfig& config,
                                           const planning_scene::PlanningSceneConstPtr& planning_scene,
                                           const moveit::core::JointModelGroup* joint_model_group)
  : config_(config)
  , planning_scene_(planning_scene)
  , joint_model_group_(joint_model_group)
{
}

std::vector<IKCandidate> IKCandidateGenerator::generateIKCandidates(const std::vector<PoseCandidate>& poses,
                                                                    const moveit::core::RobotState& seed_state,
                                                                    std::size_t layer_index) const
{
  std::vector<IKCandidate> candidates;
  if (joint_model_group_ == nullptr || planning_scene_ == nullptr) {
    return candidates;
  }

  StateValidityChecker validity_checker(config_, planning_scene_, joint_model_group_);
  const int attempts = std::max(1, config_.ik_attempts_per_pose);

  for (std::size_t pose_index = 0; pose_index < poses.size(); ++pose_index) {
    const auto& pose = poses[pose_index];
    for (int attempt = 0; attempt < attempts; ++attempt) {
      moveit::core::RobotState state(seed_state);
      if (attempt > 0) {
        if (attempt % 4 == 0) {
          state.setToRandomPositions(joint_model_group_);
        } else if (attempt % 4 == 1) {
          state.setToRandomPositionsNearBy(joint_model_group_, seed_state, config_.random_seed_distance);
        } else if (attempt % 4 == 2) {
          state.setToRandomPositionsNearBy(joint_model_group_, seed_state, config_.random_seed_distance * 2.0);
        } else {
          state.setToRandomPositionsNearBy(joint_model_group_, seed_state, config_.random_seed_distance * 0.5);
        }
        state.update();
      }

      if (!state.setFromIK(joint_model_group_, pose.pose, config_.end_effector_link, config_.ik_timeout)) {
        continue;
      }
      state.update();

      if (!validity_checker.validateCandidate(state)) {
        continue;
      }

      if (!isDistinct(candidates, state, joint_model_group_)) {
        continue;
      }

      IKCandidate candidate(state);
      candidate.target_pose = pose.pose;
      candidate.layer_index = layer_index;
      candidate.pose_index = pose_index;
      candidate.score = pose.score * config_.pose_preference_weight +
                        seed_state.distance(state, joint_model_group_) * config_.joint_distance_weight +
                        jointLimitPenalty(state, joint_model_group_) * config_.joint_limit_weight;
      candidates.push_back(candidate);
    }
  }

  std::sort(candidates.begin(), candidates.end(), [](const IKCandidate& lhs, const IKCandidate& rhs) {
    return lhs.score < rhs.score;
  });
  if (static_cast<int>(candidates.size()) > config_.max_candidates_per_layer) {
    const auto keep_count = static_cast<std::size_t>(std::max(1, config_.max_candidates_per_layer));
    candidates.erase(candidates.begin() + keep_count, candidates.end());
  }
  return candidates;
}

}  // namespace proj
