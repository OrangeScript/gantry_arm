#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <moveit/moveit_cpp/moveit_cpp.hpp>
#include <moveit/moveit_cpp/planning_component.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit/planning_scene_monitor/planning_scene_monitor.hpp>
#include <moveit/robot_state/cartesian_interpolator.hpp>
#include <moveit/robot_trajectory/robot_trajectory.hpp>
#include <moveit/task_constructor/stage.h>
#include <moveit/task_constructor/storage.h>
#include <moveit/task_constructor/stages/fixed_state.h>
#include <moveit/task_constructor/task.h>
#include <moveit/trajectory_processing/time_optimal_trajectory_generation.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Vector3.hpp>

namespace mtc = moveit::task_constructor;
namespace mps = planning_scene_monitor;

namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kTinyValue = 1e-8;
constexpr double kDuplicatePointDistance = 1e-4;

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

    const bool half_turn = (roll_count % 2 == 0) && (step_index == roll_count / 2);
    if (!half_turn && static_cast<int>(values.size()) < roll_count) {
      values.push_back(-step);
    }
  }

  return values;
}

std::vector<double> buildCenteredPitchSamples(int pitch_count, double pitch_range_rad)
{
  std::vector<double> values;
  values.reserve(static_cast<std::size_t>(std::max(1, pitch_count)));

  if (pitch_count <= 1) {
    values.push_back(0.0);
    return values;
  }

  for (int pitch_index = 0; pitch_index < pitch_count; ++pitch_index) {
    const double ratio = static_cast<double>(pitch_index) / static_cast<double>(pitch_count - 1);
    values.push_back(-pitch_range_rad + 2.0 * pitch_range_rad * ratio);
  }

  std::stable_sort(values.begin(), values.end(), [](double lhs, double rhs) {
    const double lhs_abs = std::abs(lhs);
    const double rhs_abs = std::abs(rhs);
    if (std::abs(lhs_abs - rhs_abs) < 1e-9) {
      return lhs > rhs;
    }
    return lhs_abs < rhs_abs;
  });

  return values;
}

Eigen::Isometry3d poseMsgToEigen(const geometry_msgs::msg::Pose& pose)
{
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.translation() = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);

  Eigen::Quaterniond quaternion(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
  transform.linear() = quaternion.normalized().toRotationMatrix();
  return transform;
}

geometry_msgs::msg::Point transformPoint(const Eigen::Isometry3d& transform, const geometry_msgs::msg::Point& point)
{
  const Eigen::Vector3d input(point.x, point.y, point.z);
  const Eigen::Vector3d output = transform * input;

  geometry_msgs::msg::Point result;
  result.x = output.x();
  result.y = output.y();
  result.z = output.z();
  return result;
}
}  // namespace

class PrecomputedTrajectoryStage : public mtc::PropagatingForward
{
public:
  PrecomputedTrajectoryStage(const std::string& name, const robot_trajectory::RobotTrajectoryPtr& trajectory)
  : mtc::PropagatingForward(name), trajectory_(trajectory)
  {
  }

  void computeForward(const mtc::InterfaceState& from) override
  {
    if (!trajectory_ || trajectory_->getWayPointCount() < 2) {
      silentFailure();
      return;
    }

    auto next_scene = from.scene()->diff();
    next_scene->setCurrentState(trajectory_->getLastWayPoint());
    next_scene->getCurrentStateNonConst().update();

    mtc::SubTrajectory sub_trajectory;
    sub_trajectory.setTrajectory(trajectory_);
    sub_trajectory.setComment("precomputed welding trajectory");
    sub_trajectory.setPlannerId("precomputed");
    sub_trajectory.setCost(robot_trajectory::pathLength(*trajectory_));

    mtc::InterfaceState to(next_scene);
    forwardProperties(from, to);
    sendForward(from, std::move(to), std::move(sub_trajectory));
  }

private:
  robot_trajectory::RobotTrajectoryPtr trajectory_;
};

class WeldMtcPlannerNode : public rclcpp::Node
{
public:
  using Task = mtc::Task;

  explicit WeldMtcPlannerNode(const rclcpp::NodeOptions& options)
  : Node("weld_mtc_planner_node", options)
  {
    planning_group_ = getOrDeclareParameter<std::string>("planning_group", "whole");
    end_effector_link_ = getOrDeclareParameter<std::string>("end_effector_link", "eef");
    target_topic_ = getOrDeclareParameter<std::string>("target_topic", "/task_waypoints");
    pose_reference_frame_ = getOrDeclareParameter<std::string>("pose_reference_frame", "world");

    num_roll_samples_ = getOrDeclareParameter<int>("num_roll_samples", 24);
    num_pitch_samples_ = getOrDeclareParameter<int>("num_pitch_samples", 5);
    pitch_range_degrees_ = getOrDeclareParameter<double>("pitch_range_degrees", 20.0);
    beam_width_ = getOrDeclareParameter<int>("beam_width", 8);
    ik_timeout_seconds_ = getOrDeclareParameter<double>("ik_timeout_seconds", 0.03);
    stage_timeout_seconds_ = getOrDeclareParameter<double>("stage_timeout_seconds", 8.0);
    approach_planning_time_ = getOrDeclareParameter<double>("approach_planning_time", 8.0);
    approach_planning_attempts_ = getOrDeclareParameter<int>("approach_planning_attempts", 10);
    max_velocity_scale_ = getOrDeclareParameter<double>("max_velocity_scale", 0.08);
    max_acceleration_scale_ = getOrDeclareParameter<double>("max_acceleration_scale", 0.08);

    cartesian_step_ = getOrDeclareParameter<double>("cartesian_step", 0.003);
    cartesian_min_fraction_ = getOrDeclareParameter<double>("cartesian_min_fraction", 0.995);
    cartesian_rotational_precision_ = getOrDeclareParameter<double>("cartesian_rotational_precision", 0.02);
    orientation_reference_axis_ = getOrDeclareParameter<std::vector<double>>(
      "orientation_reference_axis", std::vector<double>{ 0.0, 0.0, -1.0 });
    tool_rpy_offset_ = getOrDeclareParameter<std::vector<double>>(
      "tool_rpy_offset", std::vector<double>{ 0.0, 0.0, 0.0 });
    auto_execute_ = getOrDeclareParameter<bool>("auto_execute", false);

    if (tool_rpy_offset_.size() == 3) {
      tool_offset_.setRPY(tool_rpy_offset_[0], tool_rpy_offset_[1], tool_rpy_offset_[2]);
      tool_offset_.normalize();
    } else {
      tool_offset_.setRPY(0.0, 0.0, 0.0);
    }

    waypoint_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
      target_topic_,
      10,
      std::bind(&WeldMtcPlannerNode::waypointsCallback, this, std::placeholders::_1));

    RCLCPP_INFO(
      get_logger(),
      "焊接规划节点已启动：topic=%s, group=%s, eef=%s, beam_width=%d。",
      target_topic_.c_str(),
      planning_group_.c_str(),
      end_effector_link_.c_str(),
      beam_width_);
  }

private:
  struct BeamCandidate
  {
    moveit::core::RobotStatePtr state;
    std::vector<robot_trajectory::RobotTrajectoryPtr> trajectories;
    double score{ std::numeric_limits<double>::infinity() };
  };

  template <typename T>
  T getOrDeclareParameter(const std::string& name, const T& default_value)
  {
    if (has_parameter(name)) {
      return get_parameter(name).get_value<T>();
    }
    return declare_parameter<T>(name, default_value);
  }

  void ensurePlanningContext()
  {
    if (moveit_cpp_ && planning_component_) {
      return;
    }

    auto self = std::shared_ptr<rclcpp::Node>(this, [](rclcpp::Node*) {});
    moveit_cpp_ = std::make_shared<moveit_cpp::MoveItCpp>(self);
    planning_component_ = std::make_shared<moveit_cpp::PlanningComponent>(planning_group_, moveit_cpp_);
  }

  planning_scene::PlanningScenePtr capturePlanningScene()
  {
    ensurePlanningContext();

    auto monitor = moveit_cpp_->getPlanningSceneMonitorNonConst();
    if (!monitor) {
      throw std::runtime_error("PlanningSceneMonitor 未初始化。");
    }

    mps::LockedPlanningSceneRO locked_scene(monitor);
    if (!locked_scene) {
      throw std::runtime_error("无法读取当前规划场景。");
    }

    auto scene = locked_scene->diff();
    scene->getCurrentStateNonConst().update();
    return scene;
  }

  std::vector<geometry_msgs::msg::Point> normalizeInputPoints(
    const geometry_msgs::msg::PoseArray& message,
    const planning_scene::PlanningScene& scene,
    std::string& model_frame) const
  {
    model_frame = scene.getPlanningFrame();

    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    const std::string frame_id = message.header.frame_id.empty() ? pose_reference_frame_ : message.header.frame_id;
    if (frame_id != model_frame) {
      transform = scene.getFrameTransform(frame_id);
      if (transform.matrix().isZero(0)) {
        throw std::runtime_error("输入点的 frame_id 无法在规划场景中解析。frame=" + frame_id);
      }
    }

    std::vector<geometry_msgs::msg::Point> points;
    points.reserve(message.poses.size());

    for (const auto& pose : message.poses) {
      const geometry_msgs::msg::Point transformed = (frame_id == model_frame) ? pose.position : transformPoint(transform, pose.position);
      if (points.empty() || pointDistance(points.back(), transformed) > kDuplicatePointDistance) {
        points.push_back(transformed);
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
      throw std::runtime_error("存在重复点或过近点，无法构造焊接姿态参考方向。");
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

  std::vector<geometry_msgs::msg::Quaternion> sampleOrientationCandidates(
    std::size_t point_index,
    const std::vector<geometry_msgs::msg::Point>& points) const
  {
    const auto [from, to] = referenceSegmentForPoint(point_index, points);
    const tf2::Quaternion base_orientation = buildBaseOrientation(from, to);

    const auto pitch_samples = buildCenteredPitchSamples(std::max(1, num_pitch_samples_), pitch_range_degrees_ * kPi / 180.0);
    const auto roll_samples = buildCenteredRollSamples(std::max(1, num_roll_samples_));

    std::vector<geometry_msgs::msg::Quaternion> candidates;
    candidates.reserve(static_cast<std::size_t>(pitch_samples.size() * roll_samples.size()));

    for (double pitch : pitch_samples) {
      tf2::Quaternion local_pitch;
      local_pitch.setRPY(0.0, pitch, 0.0);
      local_pitch.normalize();

      for (double roll : roll_samples) {
        tf2::Quaternion local_roll;
        local_roll.setRPY(roll, 0.0, 0.0);
        local_roll.normalize();

        tf2::Quaternion candidate = base_orientation * local_pitch * local_roll * tool_offset_;
        candidate.normalize();
        candidates.push_back(toQuaternionMsg(candidate));
      }
    }

    return candidates;
  }

  static double jointDistance(
    const moveit::core::RobotState& lhs,
    const moveit::core::RobotState& rhs,
    const moveit::core::JointModelGroup* joint_model_group)
  {
    std::vector<double> lhs_values;
    std::vector<double> rhs_values;
    lhs.copyJointGroupPositions(joint_model_group, lhs_values);
    rhs.copyJointGroupPositions(joint_model_group, rhs_values);

    double sum = 0.0;
    for (std::size_t index = 0; index < lhs_values.size() && index < rhs_values.size(); ++index) {
      const double delta = lhs_values[index] - rhs_values[index];
      sum += delta * delta;
    }
    return std::sqrt(sum);
  }

  robot_trajectory::RobotTrajectoryPtr makeTimedTrajectory(
    const moveit::core::RobotState& start_state,
    const std::vector<moveit::core::RobotStatePtr>& cartesian_states,
    const moveit::core::RobotModelConstPtr& robot_model) const
  {
    if (cartesian_states.empty()) {
      return nullptr;
    }

    auto trajectory = std::make_shared<robot_trajectory::RobotTrajectory>(robot_model, planning_group_);
    trajectory->addSuffixWayPoint(start_state, 0.0);
    for (const auto& state : cartesian_states) {
      trajectory->addSuffixWayPoint(*state, 0.0);
    }

    trajectory_processing::TimeOptimalTrajectoryGeneration totg;
    if (!totg.computeTimeStamps(*trajectory, max_velocity_scale_, max_acceleration_scale_)) {
      return nullptr;
    }

    return trajectory;
  }

  std::optional<BeamCandidate> planApproachToFirstPoint(
    const planning_scene::PlanningScenePtr& start_scene,
    const geometry_msgs::msg::Point& target_point,
    const geometry_msgs::msg::Quaternion& orientation,
    const std::string& frame_id,
    const moveit::core::JointModelGroup* joint_model_group)
  {
    geometry_msgs::msg::PoseStamped target_pose;
    target_pose.header.frame_id = frame_id;
    target_pose.pose.position = target_point;
    target_pose.pose.orientation = orientation;

    planning_component_->setStartState(start_scene->getCurrentState());
    if (!planning_component_->setGoal(target_pose, end_effector_link_)) {
      return std::nullopt;
    }

    moveit_cpp::PlanningComponent::PlanRequestParameters parameters;
    parameters.planning_pipeline = "ompl";
    parameters.planner_id = "";
    parameters.planning_time = approach_planning_time_;
    parameters.planning_attempts = approach_planning_attempts_;
    parameters.max_velocity_scaling_factor = max_velocity_scale_;
    parameters.max_acceleration_scaling_factor = max_acceleration_scale_;

    const auto response = planning_component_->plan(parameters);
    if (!response || !response.trajectory || response.trajectory->getWayPointCount() < 2) {
      return std::nullopt;
    }

    BeamCandidate candidate;
    candidate.state = std::make_shared<moveit::core::RobotState>(response.trajectory->getLastWayPoint());
    candidate.state->update();
    candidate.trajectories.push_back(response.trajectory);
    candidate.score = robot_trajectory::pathLength(*response.trajectory) +
                      jointDistance(start_scene->getCurrentState(), *candidate.state, joint_model_group);
    return candidate;
  }

  std::vector<BeamCandidate> seedApproachBeam(
    const planning_scene::PlanningScenePtr& start_scene,
    const std::vector<geometry_msgs::msg::Point>& points,
    const std::string& frame_id,
    const moveit::core::JointModelGroup* joint_model_group)
  {
    std::vector<BeamCandidate> beam;
    const auto orientation_candidates = sampleOrientationCandidates(0, points);

    for (const auto& orientation : orientation_candidates) {
      auto candidate = planApproachToFirstPoint(start_scene, points.front(), orientation, frame_id, joint_model_group);
      if (candidate) {
        beam.push_back(std::move(*candidate));
      }
    }

    std::sort(beam.begin(), beam.end(), [](const BeamCandidate& lhs, const BeamCandidate& rhs) {
      return lhs.score < rhs.score;
    });

    if (beam.size() > static_cast<std::size_t>(beam_width_)) {
      beam.resize(static_cast<std::size_t>(beam_width_));
    }
    return beam;
  }

  std::optional<BeamCandidate> extendBeamCandidate(
    const BeamCandidate& source,
    std::size_t point_index,
    const std::vector<geometry_msgs::msg::Point>& points,
    const planning_scene::PlanningScenePtr& base_scene,
    const moveit::core::JointModelGroup* joint_model_group,
    const moveit::core::LinkModel* link_model,
    const moveit::core::RobotModelConstPtr& robot_model)
  {
    const auto orientation_candidates = sampleOrientationCandidates(point_index, points);

    for (const auto& orientation : orientation_candidates) {
      geometry_msgs::msg::Pose target_pose;
      target_pose.position = points[point_index];
      target_pose.orientation = orientation;

      auto endpoint_state = std::make_shared<moveit::core::RobotState>(*source.state);

      const auto validity_callback = [scene = base_scene, this](moveit::core::RobotState* state,
                                                                const moveit::core::JointModelGroup* group,
                                                                const double* values) {
        state->setJointGroupPositions(group, values);
        state->update();
        return scene->isStateValid(*state, planning_group_, false);
      };

      std::vector<double> reference_values;
      source.state->copyJointGroupPositions(joint_model_group, reference_values);
      const auto ik_cost = [reference_values](const geometry_msgs::msg::Pose&,
                                              const moveit::core::RobotState&,
                                              const moveit::core::JointModelGroup*,
                                              const std::vector<double>& solution) {
        double sum = 0.0;
        for (std::size_t index = 0; index < solution.size() && index < reference_values.size(); ++index) {
          const double delta = solution[index] - reference_values[index];
          sum += delta * delta;
        }
        return sum;
      };

      if (!endpoint_state->setFromIK(
            joint_model_group,
            target_pose,
            end_effector_link_,
            ik_timeout_seconds_,
            validity_callback,
            kinematics::KinematicsQueryOptions(),
            ik_cost)) {
        continue;
      }

      endpoint_state->update();

      std::vector<moveit::core::RobotStatePtr> cartesian_states;
      moveit::core::CartesianPrecision precision;
      precision.translational = cartesian_step_ * 0.5;
      precision.rotational = cartesian_rotational_precision_;

      const auto fraction = moveit::core::CartesianInterpolator::computeCartesianPath(
        source.state.get(),
        joint_model_group,
        cartesian_states,
        link_model,
        poseMsgToEigen(target_pose),
        true,
        moveit::core::MaxEEFStep(cartesian_step_),
        precision,
        validity_callback,
        kinematics::KinematicsQueryOptions(),
        ik_cost);

      if (fraction.value < cartesian_min_fraction_ || cartesian_states.empty()) {
        continue;
      }

      auto trajectory = makeTimedTrajectory(*source.state, cartesian_states, robot_model);
      if (!trajectory || trajectory->getWayPointCount() < 2) {
        continue;
      }

      BeamCandidate next;
      next.state = std::make_shared<moveit::core::RobotState>(trajectory->getLastWayPoint());
      next.state->update();
      next.trajectories = source.trajectories;
      next.trajectories.push_back(trajectory);
      next.score = source.score + robot_trajectory::pathLength(*trajectory) +
                   jointDistance(*source.state, *next.state, joint_model_group);
      return next;
    }

    return std::nullopt;
  }

  std::optional<BeamCandidate> planWholeWeldPath(
    const planning_scene::PlanningScenePtr& start_scene,
    const std::vector<geometry_msgs::msg::Point>& points,
    const std::string& frame_id)
  {
    const auto robot_model = start_scene->getRobotModel();
    const auto* joint_model_group = robot_model->getJointModelGroup(planning_group_);
    const auto* link_model = robot_model->getLinkModel(end_effector_link_);

    if (!joint_model_group) {
      throw std::runtime_error("规划组不存在: " + planning_group_);
    }
    if (!link_model) {
      throw std::runtime_error("末端链路不存在: " + end_effector_link_);
    }

    auto beam = seedApproachBeam(start_scene, points, frame_id, joint_model_group);
    if (beam.empty()) {
      return std::nullopt;
    }

    for (std::size_t point_index = 1; point_index < points.size(); ++point_index) {
      std::vector<BeamCandidate> expanded;
      expanded.reserve(beam.size());

      for (const auto& candidate : beam) {
        auto next = extendBeamCandidate(candidate, point_index, points, start_scene, joint_model_group, link_model, robot_model);
        if (next) {
          expanded.push_back(std::move(*next));
        }
      }

      if (expanded.empty()) {
        return std::nullopt;
      }

      std::sort(expanded.begin(), expanded.end(), [](const BeamCandidate& lhs, const BeamCandidate& rhs) {
        return lhs.score < rhs.score;
      });

      if (expanded.size() > static_cast<std::size_t>(beam_width_)) {
        expanded.resize(static_cast<std::size_t>(beam_width_));
      }

      beam = std::move(expanded);
    }

    return beam.front();
  }

  Task buildTask(const planning_scene::PlanningScenePtr& start_scene,
                 const std::vector<robot_trajectory::RobotTrajectoryPtr>& trajectories) const
  {
    Task task;
    task.setName("precomputed_weld_task");
    task.loadRobotModel(std::shared_ptr<rclcpp::Node>(const_cast<WeldMtcPlannerNode*>(this), [](rclcpp::Node*) {}));
    task.enableIntrospection(true);
    task.setProperty("group", planning_group_);
    task.setProperty("ik_frame", end_effector_link_);

    task.add(std::make_unique<mtc::stages::FixedState>("planned_start", start_scene));

    for (std::size_t index = 0; index < trajectories.size(); ++index) {
      const std::string name = (index == 0)
                                 ? "approach_first_weld_point"
                                 : "linear_weld_segment_" + std::to_string(index);
      task.add(std::make_unique<PrecomputedTrajectoryStage>(name, trajectories[index]));
    }

    return task;
  }

  void planTaskForWaypoints(geometry_msgs::msg::PoseArray message)
  {
    const auto reset_guard = std::shared_ptr<void>(nullptr, [this](void*) { task_running_.store(false); });

    try {
      auto start_scene = capturePlanningScene();
      std::string frame_id;
      const auto points = normalizeInputPoints(message, *start_scene, frame_id);

      if (points.size() < 2) {
        RCLCPP_ERROR(get_logger(), "有效焊接点少于 2 个，无法生成焊接轨迹。");
        return;
      }

      RCLCPP_INFO(
        get_logger(),
        "开始焊接规划：输入点=%zu，去重点后=%zu，规划坐标系=%s。",
        message.poses.size(),
        points.size(),
        frame_id.c_str());

      auto solution = planWholeWeldPath(start_scene, points, frame_id);
      if (!solution) {
        RCLCPP_ERROR(get_logger(), "束搜索 + 零空间IK探索未找到完整无碰撞焊接解。");
        return;
      }

      task_ = buildTask(start_scene, solution->trajectories);

      try {
        task_.init();
      } catch (mtc::InitStageException& exception) {
        RCLCPP_ERROR_STREAM(get_logger(), "MTC 任务初始化失败：\n" << exception);
        return;
      }

      const auto result = task_.plan(1);
      if (result != moveit::core::MoveItErrorCode::SUCCESS || task_.solutions().empty()) {
        std::ostringstream failure_stream;
        task_.explainFailure(failure_stream);
        RCLCPP_ERROR_STREAM(get_logger(), "MTC 任务包装失败：\n" << failure_stream.str());
        return;
      }

      task_.introspection().publishSolution(*task_.solutions().front());

      RCLCPP_INFO(
        get_logger(),
        "焊接任务规划成功：共 %zu 段轨迹，已发布到 MTC introspection，可在 RViz 预览。",
        solution->trajectories.size());

      if (!auto_execute_) {
        return;
      }

      const auto execute_result = task_.execute(*task_.solutions().front());
      if (execute_result != moveit::core::MoveItErrorCode::SUCCESS) {
        RCLCPP_ERROR(get_logger(), "MTC 任务执行失败，MoveItErrorCode=%d。", execute_result.val);
        return;
      }

      RCLCPP_INFO(get_logger(), "焊接任务已执行完成。");
    } catch (const std::exception& exception) {
      RCLCPP_ERROR(get_logger(), "焊接规划失败：%s", exception.what());
    }
  }

  void waypointsCallback(const geometry_msgs::msg::PoseArray::SharedPtr message)
  {
    bool expected = false;
    if (!task_running_.compare_exchange_strong(expected, true)) {
      RCLCPP_WARN(get_logger(), "已有焊接任务正在规划，忽略新输入。");
      return;
    }

    std::thread([this, message_copy = *message]() mutable {
      planTaskForWaypoints(std::move(message_copy));
    }).detach();
  }

  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr waypoint_sub_;
  std::atomic_bool task_running_{ false };

  Task task_;
  moveit_cpp::MoveItCppPtr moveit_cpp_;
  std::shared_ptr<moveit_cpp::PlanningComponent> planning_component_;

  std::string planning_group_;
  std::string end_effector_link_;
  std::string target_topic_;
  std::string pose_reference_frame_;

  int num_roll_samples_;
  int num_pitch_samples_;
  double pitch_range_degrees_;
  int beam_width_;
  double ik_timeout_seconds_;
  double stage_timeout_seconds_;
  double approach_planning_time_;
  int approach_planning_attempts_;
  double max_velocity_scale_;
  double max_acceleration_scale_;
  double cartesian_step_;
  double cartesian_min_fraction_;
  double cartesian_rotational_precision_;
  std::vector<double> orientation_reference_axis_;
  std::vector<double> tool_rpy_offset_;
  bool auto_execute_;
  tf2::Quaternion tool_offset_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);

  try {
    rclcpp::NodeOptions options;
    options.automatically_declare_parameters_from_overrides(true);

    auto node = std::make_shared<WeldMtcPlannerNode>(options);

    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();
  } catch (const std::exception& exception) {
    RCLCPP_FATAL(rclcpp::get_logger("weld_mtc_planner_node"), "节点启动失败：%s", exception.what());
    rclcpp::shutdown();
    return 1;
  }

  rclcpp::shutdown();
  return 0;
}