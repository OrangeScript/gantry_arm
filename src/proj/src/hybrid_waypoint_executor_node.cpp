#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <Eigen/Geometry>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>
#include <moveit/robot_trajectory/robot_trajectory.hpp>
#include <moveit/robot_state/conversions.hpp>
#include <moveit/trajectory_processing/time_optimal_trajectory_generation.hpp>
#include <moveit/task_constructor/container.h>
#include <moveit/task_constructor/stages/current_state.h>
#include <moveit/task_constructor/stages/fixed_state.h>
#include <moveit/task_constructor/stages/move_to.h>
#include <moveit/task_constructor/task.h>
#include <moveit/task_constructor/solvers/cartesian_path.h>
#include <moveit/task_constructor/solvers/pipeline_planner.h>
#include <moveit/robot_model/joint_model_group.hpp>
#include <moveit_msgs/msg/display_trajectory.hpp>
#include <moveit_msgs/msg/move_it_error_codes.hpp>
#include <moveit_msgs/msg/robot_state.hpp>
#include <moveit_msgs/msg/robot_trajectory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Vector3.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

namespace mtc = moveit::task_constructor;
namespace mgi = moveit::planning_interface;

namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kTinyValue = 1e-6;
constexpr double kDuplicatePointDistance = 1e-4;
constexpr double kMergeBoundaryJointTolerance = 5e-3;

geometry_msgs::msg::Quaternion toQuaternionMsg(const tf2::Quaternion& quaternion)
{
  geometry_msgs::msg::Quaternion message;
  message.x = quaternion.x();
  message.y = quaternion.y();
  message.z = quaternion.z();
  message.w = quaternion.w();
  return message;
}

double pointDistance(const geometry_msgs::msg::Point& lhs, const geometry_msgs::msg::Point& rhs)
{
  const double dx = lhs.x - rhs.x;
  const double dy = lhs.y - rhs.y;
  const double dz = lhs.z - rhs.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

tf2::Vector3 normalizedOrFallback(const std::vector<double>& values, const tf2::Vector3& fallback)
{
  if (values.size() != 3) {
    return fallback;
  }

  tf2::Vector3 vector(values[0], values[1], values[2]);
  if (vector.length2() < kTinyValue) {
    return fallback;
  }

  return vector.normalized();
}

std::vector<double> buildCenteredRollSamples(int roll_count)
{
  std::vector<double> values;
  values.reserve(static_cast<std::size_t>(std::max(1, roll_count)));

  if (roll_count <= 1) {
    values.push_back(0.0);
    return values;
  }

  values.push_back(0.0);
  for (int step_index = 1; static_cast<int>(values.size()) < roll_count; ++step_index) {
    const double step = 2.0 * kPi * static_cast<double>(step_index) / static_cast<double>(roll_count);
    values.push_back(step);

    const bool is_half_turn = (roll_count % 2 == 0) && (step_index == roll_count / 2);
    if (!is_half_turn && static_cast<int>(values.size()) < roll_count) {
      values.push_back(-step);
    }
  }

  return values;
}

std::vector<double> buildCenteredLinearSamples(double max_abs_value, int sample_count)
{
  std::vector<double> values;
  values.reserve(static_cast<std::size_t>(std::max(1, sample_count)));

  if (sample_count <= 1 || max_abs_value <= 0.0) {
    values.push_back(0.0);
    return values;
  }

  values.push_back(0.0);
  for (int step_index = 1; static_cast<int>(values.size()) < sample_count; ++step_index) {
    const double step = max_abs_value * static_cast<double>(step_index) / static_cast<double>(sample_count - 1);
    values.push_back(step);
    if (static_cast<int>(values.size()) < sample_count) {
      values.push_back(-step);
    }
  }

  return values;
}

geometry_msgs::msg::Point makePointMarkerPoint(const geometry_msgs::msg::Point& point)
{
  geometry_msgs::msg::Point output;
  output.x = point.x;
  output.y = point.y;
  output.z = point.z;
  return output;
}

geometry_msgs::msg::Pose robotStateLinkPose(const moveit::core::RobotState& state, const std::string& link_name)
{
  const Eigen::Isometry3d& transform = state.getGlobalLinkTransform(link_name);
  const Eigen::Vector3d translation = transform.translation();
  Eigen::Quaterniond orientation(transform.rotation());
  orientation.normalize();

  geometry_msgs::msg::Pose pose;
  pose.position.x = translation.x();
  pose.position.y = translation.y();
  pose.position.z = translation.z();
  pose.orientation.x = orientation.x();
  pose.orientation.y = orientation.y();
  pose.orientation.z = orientation.z();
  pose.orientation.w = orientation.w();
  return pose;
}

std::int64_t durationToNanoseconds(const builtin_interfaces::msg::Duration& duration)
{
  return static_cast<std::int64_t>(duration.sec) * 1000000000LL + static_cast<std::int64_t>(duration.nanosec);
}

builtin_interfaces::msg::Duration nanosecondsToDuration(std::int64_t nanoseconds)
{
  builtin_interfaces::msg::Duration duration;
  if (nanoseconds < 0) {
    nanoseconds = 0;
  }

  duration.sec = static_cast<std::int32_t>(nanoseconds / 1000000000LL);
  duration.nanosec = static_cast<std::uint32_t>(nanoseconds % 1000000000LL);
  return duration;
}

double jointPointL1Distance(const trajectory_msgs::msg::JointTrajectoryPoint& lhs,
                            const trajectory_msgs::msg::JointTrajectoryPoint& rhs)
{
  const std::size_t count = std::min(lhs.positions.size(), rhs.positions.size());
  double distance = 0.0;
  for (std::size_t index = 0; index < count; ++index) {
    distance += std::abs(lhs.positions[index] - rhs.positions[index]);
  }
  return distance;
}
}  // namespace

class HybridWaypointExecutorNode : public rclcpp::Node
{
public:
  using Task = mtc::Task;

  explicit HybridWaypointExecutorNode(const rclcpp::NodeOptions& options)
  : Node("hybrid_waypoint_executor_node", options)
  {
    planning_group_ = getOrDeclareParameter<std::string>("planning_group", "whole");
    end_effector_link_ = getOrDeclareParameter<std::string>("end_effector_link", "eef");
    target_topic_ = getOrDeclareParameter<std::string>("target_topic", "/task_waypoints");
    pose_reference_frame_ = getOrDeclareParameter<std::string>("pose_reference_frame", "world");
    num_roll_samples_ = getOrDeclareParameter<int>("num_roll_samples", 8);
    cartesian_step_ = getOrDeclareParameter<double>("cartesian_step", 0.005);
    cartesian_min_fraction_ = getOrDeclareParameter<double>("cartesian_min_fraction", 0.98);
    max_velocity_scale_ = getOrDeclareParameter<double>("max_velocity_scale", 0.1);
    max_acceleration_scale_ = getOrDeclareParameter<double>("max_acceleration_scale", 0.1);
    stage_timeout_seconds_ = getOrDeclareParameter<double>("stage_timeout_seconds", 4.0);
    preview_execute_ = getOrDeclareParameter<bool>("auto_execute", false);
    enable_mtc_preview_ = getOrDeclareParameter<bool>("enable_mtc_preview", false);
    local_reseed_attempts_ = getOrDeclareParameter<int>("local_reseed_attempts", 6);
    local_reseed_distance_ = getOrDeclareParameter<double>("local_reseed_distance", 0.25);
    local_reseed_max_joint_distance_ = getOrDeclareParameter<double>("local_reseed_max_joint_distance", 1.0);
    local_reseed_min_candidates_ = getOrDeclareParameter<int>("local_reseed_min_candidates", 48);
    ik_search_timeout_seconds_ = getOrDeclareParameter<double>("ik_search_timeout_seconds", 12.0);
    ik_single_attempt_timeout_seconds_ = getOrDeclareParameter<double>("ik_single_attempt_timeout_seconds", 0.03);
    cone_max_angle_deg_ = getOrDeclareParameter<double>("cone_max_angle_deg", 35.0);
    cone_angle_steps_ = getOrDeclareParameter<int>("cone_angle_steps", 5);
    cone_azimuth_samples_ = getOrDeclareParameter<int>("cone_azimuth_samples", 16);
    orientation_reference_axis_ = getOrDeclareParameter<std::vector<double>>(
      "orientation_reference_axis", std::vector<double>{0.0, 0.0, -1.0});
    tool_rpy_offset_ = getOrDeclareParameter<std::vector<double>>(
      "tool_rpy_offset", std::vector<double>{0.0, 0.0, 0.0});
    output_marker_topic_ = getOrDeclareParameter<std::string>("output_marker_topic", "/hybrid_waypoint_markers");
    output_trajectory_topic_ =
      getOrDeclareParameter<std::string>("output_trajectory_topic", "/display_planned_path");

    if (tool_rpy_offset_.size() == 3) {
      tool_offset_.setRPY(tool_rpy_offset_[0], tool_rpy_offset_[1], tool_rpy_offset_[2]);
      tool_offset_.normalize();
    } else {
      tool_offset_.setRPY(0.0, 0.0, 0.0);
    }

    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(output_marker_topic_, 10);
    display_trajectory_pub_ = create_publisher<moveit_msgs::msg::DisplayTrajectory>(output_trajectory_topic_, 10);

    waypoint_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
      target_topic_,
      10,
      std::bind(&HybridWaypointExecutorNode::waypointsCallback, this, std::placeholders::_1));

    RCLCPP_INFO(
      get_logger(),
      "Hybrid waypoint executor ready: topic=%s, group=%s, eef=%s, auto_execute=%s, mtc_preview=%s",
      target_topic_.c_str(),
      planning_group_.c_str(),
      end_effector_link_.c_str(),
      preview_execute_ ? "true" : "false",
      enable_mtc_preview_ ? "true" : "false");
  }

private:
  template <typename T>
  T getOrDeclareParameter(const std::string& name, const T& default_value)
  {
    if (has_parameter(name)) {
      return get_parameter(name).get_value<T>();
    }
    return declare_parameter<T>(name, default_value);
  }

  std::vector<geometry_msgs::msg::Point> collapsePhysicalPoints(const geometry_msgs::msg::PoseArray& message) const
  {
    std::vector<geometry_msgs::msg::Point> points;
    points.reserve(message.poses.size());

    for (const auto& pose : message.poses) {
      if (points.empty() || pointDistance(points.back(), pose.position) > kDuplicatePointDistance) {
        points.push_back(pose.position);
      }
    }

    return points;
  }

  std::pair<geometry_msgs::msg::Point, geometry_msgs::msg::Point> referenceSegmentForPoint(
    std::size_t index,
    const std::vector<geometry_msgs::msg::Point>& points) const
  {
    if (index + 1 < points.size()) {
      return { points[index], points[index + 1] };
    }

    return { points[index - 1], points[index] };
  }

  tf2::Quaternion buildBaseOrientation(const geometry_msgs::msg::Point& from,
                                       const geometry_msgs::msg::Point& to) const
  {
    tf2::Vector3 tangent(to.x - from.x, to.y - from.y, to.z - from.z);
    if (tangent.length2() < kTinyValue) {
      throw std::runtime_error("duplicate or too-close points, unable to build stable orientation");
    }
    tangent.normalize();

    tf2::Vector3 reference = normalizedOrFallback(orientation_reference_axis_, tf2::Vector3(0.0, 0.0, -1.0));
    if (std::abs(tangent.dot(reference)) > 0.95) {
      reference = tf2::Vector3(0.0, 1.0, 0.0);
    }
    if (std::abs(tangent.dot(reference)) > 0.95) {
      reference = tf2::Vector3(1.0, 0.0, 0.0);
    }

    const tf2::Vector3 lateral = reference.cross(tangent).normalized();
    const tf2::Vector3 normal = tangent.cross(lateral).normalized();

    tf2::Matrix3x3 rotation(
      tangent.x(), lateral.x(), normal.x(),
      tangent.y(), lateral.y(), normal.y(),
      tangent.z(), lateral.z(), normal.z());

    tf2::Quaternion base_orientation;
    rotation.getRotation(base_orientation);
    base_orientation.normalize();
    return base_orientation;
  }

  geometry_msgs::msg::PoseStamped makeTargetPose(std::size_t point_index,
                                                 const std::vector<geometry_msgs::msg::Point>& points,
                                                 const std::string& frame_id,
                                                 double roll) const
  {
    const auto [from, to] = referenceSegmentForPoint(point_index, points);
    const tf2::Quaternion base_orientation = buildBaseOrientation(from, to);

    tf2::Quaternion local_roll;
    local_roll.setRPY(roll, 0.0, 0.0);
    local_roll.normalize();

    tf2::Quaternion candidate = base_orientation * local_roll * tool_offset_;
    candidate.normalize();

    geometry_msgs::msg::PoseStamped target;
    target.header.frame_id = frame_id;
    target.pose.position = points[point_index];
    target.pose.orientation = toQuaternionMsg(candidate);
    return target;
  }

  std::shared_ptr<mgi::MoveGroupInterface> createMoveGroup() const
  {
    auto non_const_this = const_cast<HybridWaypointExecutorNode*>(this);
    auto node_handle = std::shared_ptr<rclcpp::Node>(non_const_this, [](rclcpp::Node*) {});
    auto move_group = std::make_shared<mgi::MoveGroupInterface>(node_handle, planning_group_);
    move_group->setPoseReferenceFrame(pose_reference_frame_);
    move_group->setEndEffectorLink(end_effector_link_);
    move_group->setMaxVelocityScalingFactor(max_velocity_scale_);
    move_group->setMaxAccelerationScalingFactor(max_acceleration_scale_);
    move_group->setPlanningTime(stage_timeout_seconds_);
    return move_group;
  }

  bool applyTrajectoryEndpointToState(const moveit_msgs::msg::RobotTrajectory& trajectory,
                                      moveit::core::RobotState& state) const
  {
    const auto& joint_trajectory = trajectory.joint_trajectory;
    if (joint_trajectory.points.empty()) {
      return false;
    }

    const std::size_t last_point_index = joint_trajectory.points.size() - 1;
    const bool updated = moveit::core::jointTrajPointToRobotState(joint_trajectory, last_point_index, state);
    if (updated) {
      state.update();
    }
    return updated;
  }

  double groupJointDistance(const moveit::core::RobotState& lhs,
                            const moveit::core::RobotState& rhs,
                            const moveit::core::JointModelGroup* joint_model_group) const
  {
    std::vector<double> lhs_values;
    std::vector<double> rhs_values;
    lhs.copyJointGroupPositions(joint_model_group, lhs_values);
    rhs.copyJointGroupPositions(joint_model_group, rhs_values);

    double distance = 0.0;
    for (std::size_t index = 0; index < std::min(lhs_values.size(), rhs_values.size()); ++index) {
      distance += std::abs(lhs_values[index] - rhs_values[index]);
    }
    return distance;
  }

  std::vector<moveit::core::RobotState> buildLocalReseedStates(const moveit::core::RobotState& seed_state,
                                                               const geometry_msgs::msg::Pose& start_pose,
                                                               const moveit::core::JointModelGroup* joint_model_group) const
  {
    std::vector<moveit::core::RobotState> candidates;
    candidates.reserve(static_cast<std::size_t>(std::max(0, local_reseed_min_candidates_)) + 1);
    candidates.push_back(seed_state);

    const auto search_start = std::chrono::steady_clock::now();
    const double search_timeout = std::max(0.1, ik_search_timeout_seconds_);
    const double single_attempt_timeout = std::max(1e-3, ik_single_attempt_timeout_seconds_);
    const int legacy_budget = std::max(0, local_reseed_attempts_);
    const int min_candidates = std::max(1, local_reseed_min_candidates_);
    const int max_total_attempts = std::max(legacy_budget, min_candidates * 200);

    int attempt = 0;
    while (attempt < max_total_attempts) {
      const auto now = std::chrono::steady_clock::now();
      const double elapsed_seconds = std::chrono::duration<double>(now - search_start).count();
      if (elapsed_seconds >= search_timeout && static_cast<int>(candidates.size()) >= min_candidates) {
        break;
      }

      moveit::core::RobotState candidate_state(seed_state);
      candidate_state.setToRandomPositionsNearBy(joint_model_group, seed_state, local_reseed_distance_);

      const bool found_ik = candidate_state.setFromIK(
        joint_model_group,
        start_pose,
        end_effector_link_,
        single_attempt_timeout);
      if (!found_ik || !candidate_state.satisfiesBounds(joint_model_group)) {
        ++attempt;
        continue;
      }

      if (groupJointDistance(seed_state, candidate_state, joint_model_group) > local_reseed_max_joint_distance_) {
        ++attempt;
        continue;
      }

      candidate_state.update();

      bool is_distinct = true;
      for (const auto& existing_state : candidates) {
        if (groupJointDistance(existing_state, candidate_state, joint_model_group) < 1e-2) {
          is_distinct = false;
          break;
        }
      }

      if (is_distinct) {
        candidates.push_back(std::move(candidate_state));
      }

      ++attempt;
    }

    return candidates;
  }

  std::vector<geometry_msgs::msg::Pose> buildConeOrientationCandidates(const geometry_msgs::msg::Pose& nominal_pose) const
  {
    std::vector<geometry_msgs::msg::Pose> candidates;
    candidates.reserve(
      1 + static_cast<std::size_t>(std::max(1, cone_angle_steps_) * std::max(1, cone_azimuth_samples_)));
    candidates.push_back(nominal_pose);

    const int angle_steps = std::max(1, cone_angle_steps_);
    const int azimuth_samples = std::max(1, cone_azimuth_samples_);
    const double max_cone_angle = std::max(0.0, cone_max_angle_deg_) * kPi / 180.0;
    if (max_cone_angle <= 1e-6) {
      return candidates;
    }

    tf2::Quaternion base_quaternion(
      nominal_pose.orientation.x,
      nominal_pose.orientation.y,
      nominal_pose.orientation.z,
      nominal_pose.orientation.w);
    base_quaternion.normalize();

    const auto tilt_values = buildCenteredLinearSamples(max_cone_angle, angle_steps);
    const auto azimuth_values = buildCenteredRollSamples(azimuth_samples);

    for (double tilt : tilt_values) {
      if (std::abs(tilt) < 1e-6) {
        continue;
      }

      for (double azimuth : azimuth_values) {
        tf2::Quaternion tilt_direction;
        tilt_direction.setRPY(0.0, 0.0, azimuth);
        tilt_direction.normalize();

        tf2::Quaternion tilt_quaternion;
        tilt_quaternion.setRPY(0.0, tilt, 0.0);
        tilt_quaternion.normalize();

        tf2::Quaternion candidate_orientation = base_quaternion * tilt_direction * tilt_quaternion;
        candidate_orientation.normalize();

        geometry_msgs::msg::Pose candidate_pose = nominal_pose;
        candidate_pose.orientation = toQuaternionMsg(candidate_orientation);
        candidates.push_back(std::move(candidate_pose));
      }
    }

    return candidates;
  }

  bool planApproachWithExploration(const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
                                   const moveit::core::RobotState& start_state,
                                   const geometry_msgs::msg::Pose& nominal_target_pose,
                                   mgi::MoveGroupInterface::Plan& selected_plan,
                                   geometry_msgs::msg::Pose& selected_target_pose,
                                   std::string& failure_details) const
  {
    const auto target_candidates = buildConeOrientationCandidates(nominal_target_pose);
    moveit::core::MoveItErrorCode best_error = moveit::core::MoveItErrorCode::FAILURE;

    for (std::size_t candidate_index = 0; candidate_index < target_candidates.size(); ++candidate_index) {
      move_group->setStartState(start_state);
      move_group->setPoseTarget(target_candidates[candidate_index], end_effector_link_);

      mgi::MoveGroupInterface::Plan candidate_plan;
      const auto candidate_result = move_group->plan(candidate_plan);
      if (candidate_result == moveit::core::MoveItErrorCode::SUCCESS) {
        selected_plan = std::move(candidate_plan);
        selected_target_pose = target_candidates[candidate_index];
        return true;
      }

      best_error = candidate_result;
    }

    std::ostringstream stream;
    stream << "approach exploration exhausted all " << target_candidates.size()
           << " orientation candidates, last_error=" << best_error.val;
    failure_details = stream.str();
    return false;
  }

  bool tryCartesianSegmentWithReseeds(const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
                                      const moveit::core::RobotState& seed_state,
                                      const geometry_msgs::msg::Pose& nominal_target_pose,
                                      moveit_msgs::msg::RobotTrajectory& winning_trajectory,
                                      moveit::core::RobotState& winning_end_state,
                                      std::string& failure_details) const
  {
    const auto robot_model = seed_state.getRobotModel();
    const auto* joint_model_group = robot_model->getJointModelGroup(planning_group_);
    if (joint_model_group == nullptr) {
      failure_details = "joint model group not found";
      return false;
    }

    const auto target_candidates = buildConeOrientationCandidates(nominal_target_pose);
    double best_fraction = -1.0;
    int best_error = moveit_msgs::msg::MoveItErrorCodes::FAILURE;
    std::size_t best_attempt = 0;
    std::size_t best_orientation = 0;

    const geometry_msgs::msg::Pose segment_start_pose = robotStateLinkPose(seed_state, end_effector_link_);

    for (std::size_t orientation_index = 0; orientation_index < target_candidates.size(); ++orientation_index) {
      const auto reseed_states = buildLocalReseedStates(seed_state, segment_start_pose, joint_model_group);

      for (std::size_t attempt = 0; attempt < reseed_states.size(); ++attempt) {
        if (groupJointDistance(seed_state, reseed_states[attempt], joint_model_group) > local_reseed_max_joint_distance_) {
          continue;
        }

        move_group->setStartState(reseed_states[attempt]);

        std::vector<geometry_msgs::msg::Pose> cartesian_waypoints;
        cartesian_waypoints.push_back(target_candidates[orientation_index]);

        moveit_msgs::msg::RobotTrajectory candidate_trajectory;
        moveit_msgs::msg::MoveItErrorCodes error_code;
        const double fraction = move_group->computeCartesianPath(
          cartesian_waypoints,
          cartesian_step_,
          candidate_trajectory,
          true,
          &error_code);

        if (fraction > best_fraction) {
          best_fraction = fraction;
          best_error = error_code.val;
          best_attempt = attempt;
          best_orientation = orientation_index;
        }

        if (fraction >= cartesian_min_fraction_ && error_code.val == moveit_msgs::msg::MoveItErrorCodes::SUCCESS) {
          moveit::core::RobotState end_state(reseed_states[attempt]);
          if (!applyTrajectoryEndpointToState(candidate_trajectory, end_state)) {
            failure_details = "trajectory solved but endpoint propagation failed";
            return false;
          }

          winning_trajectory = std::move(candidate_trajectory);
          winning_end_state = std::move(end_state);
          if (attempt > 0 || orientation_index > 0) {
            RCLCPP_INFO(
              get_logger(),
              "Cartesian segment recovered by exploration: orientation=%zu/%zu, attempt=%zu/%zu, fraction=%.6f",
              orientation_index,
              target_candidates.size() - 1,
              attempt,
              reseed_states.size() - 1,
              fraction);
          }
          return true;
        }
      }
    }

    std::ostringstream stream;
    stream << "best_fraction=" << best_fraction << ", best_error=" << best_error
           << ", orientation_candidates=" << target_candidates.size() << ", best_orientation=" << best_orientation
           << ", best_attempt=" << best_attempt;
    failure_details = stream.str();
    return false;
  }

  std::shared_ptr<mtc::solvers::CartesianPath> createCartesianPlanner() const
  {
    auto planner = std::make_shared<mtc::solvers::CartesianPath>();
    planner->setStepSize(cartesian_step_);
    planner->setMinFraction(cartesian_min_fraction_);
    planner->setMaxVelocityScalingFactor(max_velocity_scale_);
    planner->setMaxAccelerationScalingFactor(max_acceleration_scale_);
    planner->setIKFrame(end_effector_link_);
    return planner;
  }

  std::shared_ptr<mtc::solvers::PipelinePlanner> createFreePlanner() const
  {
    auto planner = std::make_shared<mtc::solvers::PipelinePlanner>(
      std::shared_ptr<rclcpp::Node>(const_cast<HybridWaypointExecutorNode*>(this), [](rclcpp::Node*) {}));
    planner->setMaxVelocityScalingFactor(max_velocity_scale_);
    planner->setMaxAccelerationScalingFactor(max_acceleration_scale_);
    return planner;
  }

  void publishMarkers(const std::vector<geometry_msgs::msg::PoseStamped>& target_poses,
                      std::size_t completed_segments,
                      const std::string& frame_id) const
  {
    visualization_msgs::msg::MarkerArray marker_array;

    visualization_msgs::msg::Marker clear_marker;
    clear_marker.header.frame_id = frame_id;
    clear_marker.ns = "hybrid_waypoints";
    clear_marker.id = 0;
    clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
    marker_array.markers.push_back(clear_marker);

    visualization_msgs::msg::Marker line_strip;
    line_strip.header.frame_id = frame_id;
    line_strip.ns = "hybrid_waypoints";
    line_strip.id = 1;
    line_strip.type = visualization_msgs::msg::Marker::LINE_STRIP;
    line_strip.action = visualization_msgs::msg::Marker::ADD;
    line_strip.scale.x = 0.01;
    line_strip.color.r = 0.15f;
    line_strip.color.g = 0.9f;
    line_strip.color.b = 0.6f;
    line_strip.color.a = 1.0f;
    for (const auto& pose : target_poses) {
      line_strip.points.push_back(makePointMarkerPoint(pose.pose.position));
    }
    marker_array.markers.push_back(line_strip);

    for (std::size_t index = 0; index < target_poses.size(); ++index) {
      visualization_msgs::msg::Marker sphere;
      sphere.header.frame_id = frame_id;
      sphere.ns = "hybrid_waypoints";
      sphere.id = static_cast<int>(index + 10);
      sphere.type = visualization_msgs::msg::Marker::SPHERE;
      sphere.action = visualization_msgs::msg::Marker::ADD;
      sphere.pose = target_poses[index].pose;
      sphere.scale.x = 0.03;
      sphere.scale.y = 0.03;
      sphere.scale.z = 0.03;
      const bool completed = index <= completed_segments;
      sphere.color.r = completed ? 0.1f : 0.9f;
      sphere.color.g = completed ? 0.7f : 0.4f;
      sphere.color.b = completed ? 0.2f : 0.1f;
      sphere.color.a = 0.9f;
      marker_array.markers.push_back(sphere);
    }

    marker_pub_->publish(marker_array);
  }

  void publishDisplayTrajectory(const moveit_msgs::msg::RobotState& start_state,
                                const std::vector<moveit_msgs::msg::RobotTrajectory>& trajectories) const
  {
    moveit_msgs::msg::DisplayTrajectory display;
    display.model_id = "";
    display.trajectory_start = start_state;
    display.trajectory = trajectories;
    display_trajectory_pub_->publish(display);
  }

  Task buildPreviewTask(const moveit_msgs::msg::RobotState& preview_start_state,
                        const std::vector<geometry_msgs::msg::PoseStamped>& target_poses,
                        const std::vector<moveit_msgs::msg::RobotTrajectory>& planned_segments) const
  {
    Task task;
    task.setName("hybrid waypoint preview");
    task.loadRobotModel(std::shared_ptr<rclcpp::Node>(const_cast<HybridWaypointExecutorNode*>(this), [](rclcpp::Node*) {}));
    task.setProperty("group", planning_group_);
    task.setProperty("ik_frame", end_effector_link_);
    task.enableIntrospection(true);

    auto current_state_stage = std::make_unique<mtc::stages::CurrentState>("current_state");
    task.add(std::move(current_state_stage));

    const auto free_planner = createFreePlanner();
    const auto cartesian_planner = createCartesianPlanner();

    for (std::size_t index = 0; index < target_poses.size(); ++index) {
      auto move_stage = std::make_unique<mtc::stages::MoveTo>(
        "segment_" + std::to_string(index),
        index == 0 ? std::static_pointer_cast<mtc::solvers::PlannerInterface>(free_planner)
                   : std::static_pointer_cast<mtc::solvers::PlannerInterface>(cartesian_planner));
      move_stage->setGroup(planning_group_);
      move_stage->setIKFrame(end_effector_link_);
      move_stage->setTimeout(stage_timeout_seconds_);
      move_stage->setGoal(target_poses[index]);
      task.add(std::move(move_stage));
    }

    (void)preview_start_state;
    (void)planned_segments;
    return task;
  }

  struct RollPlanResult
  {
    double roll = 0.0;
    std::vector<geometry_msgs::msg::PoseStamped> target_poses;
    std::vector<moveit_msgs::msg::RobotTrajectory> trajectories;
    moveit_msgs::msg::RobotState start_state;
    std::size_t completed_segments = 0;
    std::string failure_reason;
    bool success = false;
  };

  RollPlanResult planForRoll(const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
                             const std::vector<geometry_msgs::msg::Point>& points,
                             const std::string& frame_id,
                             double roll,
                             bool execute_segments) const
  {
    RollPlanResult result;
    result.roll = roll;

    auto current_state = move_group->getCurrentState(2.0);
    if (!current_state) {
      result.failure_reason = "failed to get current state";
      return result;
    }

    moveit::core::RobotState propagated_state = *current_state;
    propagated_state.update();

    moveit::core::robotStateToRobotStateMsg(*current_state, result.start_state);

    result.target_poses.reserve(points.size());
    for (std::size_t index = 0; index < points.size(); ++index) {
      result.target_poses.push_back(makeTargetPose(index, points, frame_id, roll));
    }

    mgi::MoveGroupInterface::Plan first_plan;
    geometry_msgs::msg::Pose selected_first_pose;
    std::string approach_failure_details;
    const bool first_plan_success = planApproachWithExploration(
      move_group,
      propagated_state,
      result.target_poses.front().pose,
      first_plan,
      selected_first_pose,
      approach_failure_details);
    if (!first_plan_success) {
      result.failure_reason = "failed to plan approach to first waypoint: " + approach_failure_details;
      return result;
    }

    result.target_poses.front().pose = selected_first_pose;

    result.trajectories.push_back(first_plan.trajectory);
    result.completed_segments = 1;
    publishDisplayTrajectory(result.start_state, result.trajectories);
    publishMarkers(result.target_poses, 0, frame_id);

    if (execute_segments) {
      const auto exec_result = move_group->execute(first_plan);
      if (exec_result != moveit::core::MoveItErrorCode::SUCCESS) {
        result.failure_reason = "failed to execute approach plan";
        return result;
      }
      current_state = move_group->getCurrentState(2.0);
      if (!current_state) {
        result.failure_reason = "failed to refresh robot state after approach execution";
        return result;
      }
      propagated_state = *current_state;
      propagated_state.update();
    } else if (!applyTrajectoryEndpointToState(first_plan.trajectory, propagated_state)) {
      result.failure_reason = "failed to propagate planned end state after approach";
      return result;
    }

    for (std::size_t index = 1; index < result.target_poses.size(); ++index) {
      if (execute_segments) {
        auto latest_state = move_group->getCurrentState(2.0);
        if (!latest_state) {
          result.failure_reason = "failed to refresh robot state before cartesian segment";
          return result;
        }
        propagated_state = *latest_state;
        propagated_state.update();
      }

      moveit_msgs::msg::RobotTrajectory cartesian_trajectory;
      moveit::core::RobotState segment_end_state(propagated_state);
      std::string segment_failure_details;
      const bool segment_success = tryCartesianSegmentWithReseeds(
        move_group,
        propagated_state,
        result.target_poses[index].pose,
        cartesian_trajectory,
        segment_end_state,
        segment_failure_details);

      if (!segment_success) {
        std::ostringstream failure;
        failure << "cartesian segment " << index << " failed after local reseed, " << segment_failure_details;
        result.failure_reason = failure.str();
        return result;
      }

      result.trajectories.push_back(cartesian_trajectory);
      result.completed_segments = index + 1;
      publishDisplayTrajectory(result.start_state, result.trajectories);
      publishMarkers(result.target_poses, index, frame_id);

      if (execute_segments) {
        move_group->setStartState(propagated_state);
        const auto exec_result = move_group->execute(cartesian_trajectory);
        if (exec_result != moveit::core::MoveItErrorCode::SUCCESS) {
          std::ostringstream failure;
          failure << "failed to execute cartesian segment " << index;
          result.failure_reason = failure.str();
          return result;
        }
        auto latest_state = move_group->getCurrentState(2.0);
        if (!latest_state) {
          std::ostringstream failure;
          failure << "failed to refresh robot state after cartesian segment " << index;
          result.failure_reason = failure.str();
          return result;
        }
        propagated_state = *latest_state;
        propagated_state.update();
      } else {
        propagated_state = std::move(segment_end_state);
      }
    }

    result.success = true;
    return result;
  }

  bool executePlannedResult(const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
                            const RollPlanResult& plan_result,
                            const std::string& frame_id) const
  {
    if (plan_result.trajectories.empty()) {
      RCLCPP_ERROR(get_logger(), "execution requested but no planned segments are available");
      return false;
    }

    moveit_msgs::msg::RobotTrajectory merged_trajectory = plan_result.trajectories.front();
    auto& merged_joint_trajectory = merged_trajectory.joint_trajectory;

    if (merged_joint_trajectory.points.empty()) {
      RCLCPP_ERROR(get_logger(), "execution requested but first segment trajectory has no points");
      return false;
    }

    std::int64_t merged_end_time_ns = durationToNanoseconds(merged_joint_trajectory.points.back().time_from_start);

    for (std::size_t segment_index = 1; segment_index < plan_result.trajectories.size(); ++segment_index) {
      const auto& segment_joint_trajectory = plan_result.trajectories[segment_index].joint_trajectory;
      if (segment_joint_trajectory.points.empty()) {
        continue;
      }

      if (merged_joint_trajectory.joint_names != segment_joint_trajectory.joint_names) {
        RCLCPP_ERROR(
          get_logger(),
          "cannot merge segment %zu for execution because joint ordering differs",
          segment_index);
        return false;
      }

      const auto& merged_last_point = merged_joint_trajectory.points.back();
      const auto& segment_first_point = segment_joint_trajectory.points.front();
      if (merged_last_point.positions.size() != segment_first_point.positions.size()) {
        RCLCPP_ERROR(
          get_logger(),
          "cannot merge segment %zu because boundary point dimensions differ",
          segment_index);
        return false;
      }

      const double boundary_distance = jointPointL1Distance(merged_last_point, segment_first_point);
      if (boundary_distance > kMergeBoundaryJointTolerance) {
        RCLCPP_ERROR(
          get_logger(),
          "segment %zu is not continuous with previous segment (joint L1 distance=%.6f)",
          segment_index,
          boundary_distance);
        return false;
      }

      const std::int64_t segment_start_time_ns = durationToNanoseconds(segment_joint_trajectory.points.front().time_from_start);

      for (std::size_t point_index = 1; point_index < segment_joint_trajectory.points.size(); ++point_index) {
        auto shifted_point = segment_joint_trajectory.points[point_index];
        const std::int64_t point_time_ns = durationToNanoseconds(shifted_point.time_from_start);
        const std::int64_t relative_time_ns = std::max<std::int64_t>(0, point_time_ns - segment_start_time_ns);
        shifted_point.time_from_start = nanosecondsToDuration(merged_end_time_ns + relative_time_ns);
        merged_joint_trajectory.points.push_back(std::move(shifted_point));
      }

      merged_end_time_ns = durationToNanoseconds(merged_joint_trajectory.points.back().time_from_start);
    }

    const auto robot_model = move_group->getRobotModel();
    if (!robot_model) {
      RCLCPP_ERROR(get_logger(), "failed to access robot model for merged trajectory retiming");
      return false;
    }

    moveit::core::RobotState start_state(robot_model);
    moveit::core::robotStateMsgToRobotState(plan_result.start_state, start_state);
    robot_trajectory::RobotTrajectory merged_robot_trajectory(robot_model, planning_group_);
    merged_robot_trajectory.setRobotTrajectoryMsg(start_state, merged_trajectory);

    trajectory_processing::TimeOptimalTrajectoryGeneration retimer;
    const bool retimed = retimer.computeTimeStamps(
      merged_robot_trajectory,
      max_velocity_scale_,
      max_acceleration_scale_);
    if (!retimed) {
      RCLCPP_ERROR(get_logger(), "failed to retime merged trajectory");
      return false;
    }

    merged_robot_trajectory.getRobotTrajectoryMsg(merged_trajectory);

    publishDisplayTrajectory(plan_result.start_state, std::vector<moveit_msgs::msg::RobotTrajectory>{ merged_trajectory });

    mgi::MoveGroupInterface::Plan merged_plan;
    merged_plan.trajectory = merged_trajectory;
    const auto exec_result = move_group->execute(merged_plan);
    if (exec_result != moveit::core::MoveItErrorCode::SUCCESS) {
      RCLCPP_ERROR(get_logger(), "execution failed for merged trajectory");
      return false;
    }

    if (!plan_result.target_poses.empty()) {
      publishMarkers(plan_result.target_poses, plan_result.target_poses.size() - 1, frame_id);
    }

    return true;
  }

  void handleWaypoints(const geometry_msgs::msg::PoseArray& message)
  {
    const auto reset_guard = std::shared_ptr<void>(nullptr, [this](void*) {
      task_running_.store(false);
    });

    const auto physical_points = collapsePhysicalPoints(message);
    if (physical_points.size() < 2) {
      RCLCPP_ERROR(get_logger(), "need at least 2 physical points to execute hybrid waypoint plan");
      return;
    }

    const std::string frame_id = message.header.frame_id.empty() ? pose_reference_frame_ : message.header.frame_id;
    const auto roll_samples = buildCenteredRollSamples(std::max(1, num_roll_samples_));
    auto move_group = createMoveGroup();

    RCLCPP_INFO(
      get_logger(),
      "Hybrid planning started: input=%zu, unique=%zu, frame=%s, roll_samples=%zu, execute=%s",
      message.poses.size(),
      physical_points.size(),
      frame_id.c_str(),
      roll_samples.size(),
      preview_execute_ ? "true" : "false");

    std::optional<RollPlanResult> best_result;
    for (double roll : roll_samples) {
      auto plan_result = planForRoll(move_group, physical_points, frame_id, roll, false);
      if (plan_result.success) {
        best_result = std::move(plan_result);
        break;
      }

      RCLCPP_WARN(get_logger(), "Roll %.3f failed: %s", roll, plan_result.failure_reason.c_str());
    }

    if (!best_result) {
      RCLCPP_ERROR(get_logger(), "Hybrid planner failed for all roll samples.");
      return;
    }

    if (preview_execute_) {
      if (!executePlannedResult(move_group, *best_result, frame_id)) {
        RCLCPP_ERROR(get_logger(), "Hybrid plan was found but execution failed.");
        return;
      }
    }

    if (enable_mtc_preview_) {
      task_ = buildPreviewTask(best_result->start_state, best_result->target_poses, best_result->trajectories);
      try {
        task_.init();
        const auto result = task_.plan(1);
        if (result == moveit::core::MoveItErrorCode::SUCCESS && !task_.solutions().empty()) {
          task_.introspection().publishSolution(*task_.solutions().front());
        } else {
          RCLCPP_WARN(
            get_logger(),
            "MTC preview task failed independently of the online stepwise planner. This preview re-solves from scratch and does not reuse local reseed decisions.");
        }
      } catch (const std::exception& exception) {
        RCLCPP_WARN(get_logger(), "Preview task generation failed: %s", exception.what());
      }
    }

    RCLCPP_INFO(
      get_logger(),
      "Hybrid plan succeeded with roll=%.3f, segments=%zu, auto_execute=%s",
      best_result->roll,
      best_result->trajectories.size(),
      preview_execute_ ? "true" : "false");
  }

  void waypointsCallback(const geometry_msgs::msg::PoseArray::SharedPtr message)
  {
    bool expected = false;
    if (!task_running_.compare_exchange_strong(expected, true)) {
      RCLCPP_WARN(get_logger(), "hybrid planner is already running; ignoring new waypoint set");
      return;
    }

    std::thread([this, message_copy = *message]() mutable {
      handleWaypoints(message_copy);
    }).detach();
  }

  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr waypoint_sub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<moveit_msgs::msg::DisplayTrajectory>::SharedPtr display_trajectory_pub_;
  std::atomic_bool task_running_{ false };
  Task task_;

  std::string planning_group_;
  std::string end_effector_link_;
  std::string target_topic_;
  std::string pose_reference_frame_;
  std::string output_marker_topic_;
  std::string output_trajectory_topic_;
  int num_roll_samples_;
  double cartesian_step_;
  double cartesian_min_fraction_;
  double max_velocity_scale_;
  double max_acceleration_scale_;
  double stage_timeout_seconds_;
  bool preview_execute_;
  bool enable_mtc_preview_;
  int local_reseed_attempts_;
  double local_reseed_distance_;
  double local_reseed_max_joint_distance_;
  int local_reseed_min_candidates_;
  double ik_search_timeout_seconds_;
  double ik_single_attempt_timeout_seconds_;
  double cone_max_angle_deg_;
  int cone_angle_steps_;
  int cone_azimuth_samples_;
  std::vector<double> orientation_reference_axis_;
  std::vector<double> tool_rpy_offset_;
  tf2::Quaternion tool_offset_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);

  try {
    rclcpp::NodeOptions options;
    options.automatically_declare_parameters_from_overrides(true);

    auto node = std::make_shared<HybridWaypointExecutorNode>(options);
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();
  } catch (const std::exception& exception) {
    RCLCPP_FATAL(rclcpp::get_logger("hybrid_waypoint_executor_node"), "node startup failed: %s", exception.what());
    rclcpp::shutdown();
    return 1;
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("hybrid_waypoint_executor_node"), "node startup failed: unknown exception");
    rclcpp::shutdown();
    return 1;
  }

  rclcpp::shutdown();
  return 0;
}
