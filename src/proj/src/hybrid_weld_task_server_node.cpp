#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>
#include <moveit/robot_model/joint_model_group.hpp>
#include <moveit/robot_state/conversions.hpp>
#include <moveit/robot_trajectory/robot_trajectory.hpp>
#include <moveit/trajectory_processing/time_optimal_trajectory_generation.hpp>
#include <moveit_msgs/msg/display_trajectory.hpp>
#include <moveit_msgs/msg/move_it_error_codes.hpp>
#include <moveit_msgs/msg/robot_state.hpp>
#include <moveit_msgs/msg/robot_trajectory.hpp>
#include <proj_interfaces/action/execute_hybrid_weld_task.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Vector3.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker_array.hpp>

#if __has_include(<tf2_geometry_msgs/tf2_geometry_msgs.hpp>)
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#else
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#endif

#if __has_include(<moveit/planning_scene_monitor/planning_scene_monitor.hpp>)
#include <moveit/planning_scene_monitor/planning_scene_monitor.hpp>
#else
#include <moveit/planning_scene_monitor/planning_scene_monitor.h>
#endif

namespace mgi = moveit::planning_interface;

namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kTinyValue = 1e-9;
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

tf2::Quaternion toTfQuaternion(const geometry_msgs::msg::Quaternion& quaternion)
{
  return tf2::Quaternion(quaternion.x, quaternion.y, quaternion.z, quaternion.w);
}

double quaternionAngularDistance(const geometry_msgs::msg::Quaternion& lhs,
                                 const geometry_msgs::msg::Quaternion& rhs)
{
  tf2::Quaternion left = toTfQuaternion(lhs);
  tf2::Quaternion right = toTfQuaternion(rhs);
  left.normalize();
  right.normalize();
  const double dot = std::clamp(std::abs(left.dot(right)), 0.0, 1.0);
  return 2.0 * std::acos(dot);
}

double pointDistance(const geometry_msgs::msg::Point& lhs, const geometry_msgs::msg::Point& rhs)
{
  const double dx = lhs.x - rhs.x;
  const double dy = lhs.y - rhs.y;
  const double dz = lhs.z - rhs.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

tf2::Vector3 toVector(const geometry_msgs::msg::Point& point)
{
  return tf2::Vector3(point.x, point.y, point.z);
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

double normalizeAngle(double angle)
{
  while (angle > kPi) {
    angle -= 2.0 * kPi;
  }
  while (angle < -kPi) {
    angle += 2.0 * kPi;
  }
  return angle;
}

double angularDistance(double lhs, double rhs)
{
  return std::abs(normalizeAngle(lhs - rhs));
}
}  // namespace

class HybridWeldTaskServerNode : public rclcpp::Node
{
public:
  using ExecuteHybridWeldTask = proj_interfaces::action::ExecuteHybridWeldTask;
  using GoalHandleExecuteHybridWeldTask = rclcpp_action::ServerGoalHandle<ExecuteHybridWeldTask>;

  explicit HybridWeldTaskServerNode(const rclcpp::NodeOptions& options)
  : Node("hybrid_weld_task_server_node", options)
  , tf_buffer_(get_clock())
  , tf_listener_(tf_buffer_)
  {
    planning_group_ = getOrDeclareParameter<std::string>("planning_group", "whole");
    end_effector_link_ = getOrDeclareParameter<std::string>("end_effector_link", "eef");
    robot_description_param_ = getOrDeclareParameter<std::string>("robot_description_param", "robot_description");
    pose_reference_frame_ = getOrDeclareParameter<std::string>("pose_reference_frame", "world");
    action_name_ = getOrDeclareParameter<std::string>("action_name", "execute_hybrid_weld_task");
    output_trajectory_topic_ =
      getOrDeclareParameter<std::string>("output_trajectory_topic", "/display_planned_path");
    output_marker_topic_ = getOrDeclareParameter<std::string>("output_marker_topic", "/hybrid_weld_markers");

    cartesian_step_ = getOrDeclareParameter<double>("cartesian_step", 0.005);
    beam_width_ = getOrDeclareParameter<int>("beam_width", 8);
    roll_samples_ = getOrDeclareParameter<int>("roll_samples", 16);
    approach_roll_samples_ = getOrDeclareParameter<int>("approach_roll_samples", 8);
    approach_beam_width_ = getOrDeclareParameter<int>("approach_beam_width", 3);
    approach_nullspace_samples_ = getOrDeclareParameter<int>("approach_nullspace_samples", 4);
    corner_roll_samples_ = getOrDeclareParameter<int>("corner_roll_samples", 8);
    corner_orientation_steps_ = getOrDeclareParameter<int>("corner_orientation_steps", 4);
    corner_nullspace_samples_per_step_ = getOrDeclareParameter<int>("corner_nullspace_samples_per_step", 3);
    corner_beam_width_ = getOrDeclareParameter<int>("corner_beam_width", 4);
    nullspace_samples_per_step_ = getOrDeclareParameter<int>("nullspace_samples_per_step", 6);
    nullspace_samples_at_start_ = getOrDeclareParameter<int>("nullspace_samples_at_start", 32);
    local_reseed_distance_ = getOrDeclareParameter<double>("local_reseed_distance", 0.18);
    start_reseed_distance_ = getOrDeclareParameter<double>("start_reseed_distance", 1.0);
    transition_reseed_distance_ = getOrDeclareParameter<double>("transition_reseed_distance", 0.45);
    ik_timeout_seconds_ = getOrDeclareParameter<double>("ik_timeout_seconds", 0.035);
    approach_planning_time_ = getOrDeclareParameter<double>("approach_planning_time", 4.0);
    transition_planning_time_ = getOrDeclareParameter<double>("transition_planning_time", 2.0);
    max_free_plan_candidates_ = getOrDeclareParameter<int>("max_free_plan_candidates", 96);
    max_joint_step_ = getOrDeclareParameter<double>("max_joint_step", 0.75);
    max_corner_joint_step_ = getOrDeclareParameter<double>("max_corner_joint_step", 1.20);
    min_solution_distance_ = getOrDeclareParameter<double>("min_solution_distance", 0.03);
    weld_point_duration_ = getOrDeclareParameter<double>("weld_point_duration", 0.05);

    joint_distance_weight_ = getOrDeclareParameter<double>("joint_distance_weight", 1.0);
    gantry_motion_weight_ = getOrDeclareParameter<double>("gantry_motion_weight", 0.35);
    joint_limit_weight_ = getOrDeclareParameter<double>("joint_limit_weight", 0.05);
    roll_distance_weight_ = getOrDeclareParameter<double>("roll_distance_weight", 0.2);
    free_plan_weight_ = getOrDeclareParameter<double>("free_plan_weight", 0.2);
    pose_goal_tolerance_ = getOrDeclareParameter<double>("pose_goal_tolerance", 0.01);
    orientation_goal_tolerance_ = getOrDeclareParameter<double>("orientation_goal_tolerance", 0.08);
    tf_timeout_seconds_ = getOrDeclareParameter<double>("tf_timeout_seconds", 0.25);
    enable_fast_pose_approach_ = getOrDeclareParameter<bool>("enable_fast_pose_approach", true);
    enable_in_place_corner_transition_ =
      getOrDeclareParameter<bool>("enable_in_place_corner_transition", true);

    orientation_reference_axis_ = getOrDeclareParameter<std::vector<double>>(
      "orientation_reference_axis", std::vector<double>{ 0.0, 0.0, -1.0 });
    tool_rpy_offset_ = getOrDeclareParameter<std::vector<double>>(
      "tool_rpy_offset", std::vector<double>{ 0.0, 0.0, 0.0 });

    if (tool_rpy_offset_.size() == 3) {
      tool_offset_.setRPY(tool_rpy_offset_[0], tool_rpy_offset_[1], tool_rpy_offset_[2]);
      tool_offset_.normalize();
    } else {
      tool_offset_.setRPY(0.0, 0.0, 0.0);
    }

    display_trajectory_pub_ = create_publisher<moveit_msgs::msg::DisplayTrajectory>(output_trajectory_topic_, 10);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      output_marker_topic_, rclcpp::QoS(10).transient_local());

    action_server_ = rclcpp_action::create_server<ExecuteHybridWeldTask>(
      this,
      action_name_,
      std::bind(&HybridWeldTaskServerNode::handleGoal, this, std::placeholders::_1, std::placeholders::_2),
      std::bind(&HybridWeldTaskServerNode::handleCancel, this, std::placeholders::_1),
      std::bind(&HybridWeldTaskServerNode::handleAccepted, this, std::placeholders::_1));

    init_timer_ = create_wall_timer(
      std::chrono::milliseconds(250), std::bind(&HybridWeldTaskServerNode::initializeMoveIt, this));

    RCLCPP_INFO(
      get_logger(),
      "Hybrid weld action server ready: action=%s, group=%s, eef=%s, beam_width=%d",
      action_name_.c_str(),
      planning_group_.c_str(),
      end_effector_link_.c_str(),
      beam_width_);
  }

private:
  struct TaskPoint
  {
    geometry_msgs::msg::Point position;
    bool linear_to_next{ true };
  };

  struct StateCandidate
  {
    moveit::core::RobotState state;
    double cost{ 0.0 };
    double roll{ 0.0 };
    std::size_t parent_index{ 0 };

    explicit StateCandidate(const moveit::core::RobotState& robot_state)
    : state(robot_state)
    {
    }
  };

  struct BeamState
  {
    moveit::core::RobotState state;
    std::vector<moveit_msgs::msg::RobotTrajectory> trajectories;
    double cost{ 0.0 };
    double roll{ 0.0 };

    explicit BeamState(const moveit::core::RobotState& robot_state)
    : state(robot_state)
    {
    }
  };

  struct WeldPathCandidate
  {
    moveit::core::RobotState state;
    std::vector<moveit::core::RobotState> states;
    double incremental_cost{ 0.0 };
    double roll{ 0.0 };
    std::size_t source_index{ 0 };

    explicit WeldPathCandidate(const moveit::core::RobotState& robot_state)
    : state(robot_state)
    {
    }
  };

  struct PlanOutput
  {
    moveit_msgs::msg::RobotState start_state;
    std::vector<moveit_msgs::msg::RobotTrajectory> trajectories;
    std::vector<TaskPoint> points;
    std::string frame_id;
    double best_cost{ 0.0 };
    std::size_t completed_segments{ 0 };
    std::string failed_stage;
    std::string message;
  };

  template <typename T>
  T getOrDeclareParameter(const std::string& name, const T& default_value)
  {
    if (has_parameter(name)) {
      return get_parameter(name).get_value<T>();
    }
    return declare_parameter<T>(name, default_value);
  }

  void initializeMoveIt()
  {
    if (planning_scene_monitor_) {
      init_timer_->cancel();
      return;
    }

    auto node = shared_from_this();
    planning_scene_monitor_ = std::make_shared<planning_scene_monitor::PlanningSceneMonitor>(
      node, robot_description_param_, "hybrid_weld_task_scene");

    if (!planning_scene_monitor_->getPlanningScene()) {
      planning_scene_monitor_.reset();
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 3000, "Waiting for MoveIt robot model and planning scene...");
      return;
    }

    planning_scene_monitor_->startSceneMonitor();
    planning_scene_monitor_->startWorldGeometryMonitor();
    planning_scene_monitor_->startStateMonitor();

    init_timer_->cancel();
    RCLCPP_INFO(get_logger(), "PlanningSceneMonitor is ready for hybrid weld planning.");
  }

  rclcpp_action::GoalResponse handleGoal(
    const rclcpp_action::GoalUUID&,
    std::shared_ptr<const ExecuteHybridWeldTask::Goal> goal)
  {
    bool expected = false;
    if (!busy_.compare_exchange_strong(expected, true)) {
      RCLCPP_WARN(get_logger(), "Rejecting hybrid weld goal because another goal is active.");
      return rclcpp_action::GoalResponse::REJECT;
    }

    if (goal->task.points.size() < 2) {
      RCLCPP_WARN(get_logger(), "Rejecting hybrid weld goal: at least two points are required.");
      busy_.store(false);
      return rclcpp_action::GoalResponse::REJECT;
    }

    return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
  }

  rclcpp_action::CancelResponse handleCancel(const std::shared_ptr<GoalHandleExecuteHybridWeldTask>&)
  {
    std::lock_guard<std::mutex> lock(active_move_group_mutex_);
    if (active_move_group_) {
      active_move_group_->stop();
    }
    RCLCPP_WARN(get_logger(), "Hybrid weld goal cancel requested.");
    return rclcpp_action::CancelResponse::ACCEPT;
  }

  void handleAccepted(const std::shared_ptr<GoalHandleExecuteHybridWeldTask>& goal_handle)
  {
    std::thread([this, goal_handle]() { execute(goal_handle); }).detach();
  }

  std::shared_ptr<mgi::MoveGroupInterface> createMoveGroup() const
  {
    auto non_const_this = const_cast<HybridWeldTaskServerNode*>(this);
    auto node_handle = std::shared_ptr<rclcpp::Node>(non_const_this, [](rclcpp::Node*) {});
    auto move_group = std::make_shared<mgi::MoveGroupInterface>(node_handle, planning_group_);
    move_group->setPoseReferenceFrame(pose_reference_frame_);
    move_group->setEndEffectorLink(end_effector_link_);
    return move_group;
  }

  void execute(const std::shared_ptr<GoalHandleExecuteHybridWeldTask>& goal_handle)
  {
    std::lock_guard<std::mutex> execution_lock(execution_mutex_);

    auto result = std::make_shared<ExecuteHybridWeldTask::Result>();
    auto feedback = std::make_shared<ExecuteHybridWeldTask::Feedback>();
    const auto goal = goal_handle->get_goal();
    const std::size_t total_segments = goal->task.points.size() - 1;

    auto reset_guard = std::shared_ptr<void>(nullptr, [this](void*) {
      {
        std::lock_guard<std::mutex> lock(active_move_group_mutex_);
        active_move_group_.reset();
      }
      busy_.store(false);
    });

    auto finish_with_error =
      [&](const std::string& message, const std::string& failed_stage, std::size_t completed_segments, bool canceled) {
        result->success = false;
        result->completed_segments = static_cast<uint32_t>(completed_segments);
        result->total_segments = static_cast<uint32_t>(total_segments);
        result->best_cost = 0.0;
        result->failed_stage = failed_stage;
        result->message = message;
        if (canceled) {
          goal_handle->canceled(result);
        } else {
          goal_handle->abort(result);
        }
      };

    auto publish_feedback = [&](const std::string& stage, std::size_t current_segment, float progress) {
      feedback->stage = stage;
      feedback->current_segment = static_cast<uint32_t>(current_segment);
      feedback->total_segments = static_cast<uint32_t>(total_segments);
      feedback->progress = progress;
      goal_handle->publish_feedback(feedback);
    };

    if (!planning_scene_monitor_) {
      finish_with_error("PlanningSceneMonitor is not ready yet.", "initialization", 0, false);
      return;
    }

    if (goal_handle->is_canceling()) {
      finish_with_error("Goal canceled before planning started.", "canceled", 0, true);
      return;
    }

    auto move_group = createMoveGroup();
    move_group->setMaxVelocityScalingFactor(clamp(goal->velocity_scale, 0.01, 1.0));
    move_group->setMaxAccelerationScalingFactor(clamp(goal->acceleration_scale, 0.01, 1.0));
    {
      std::lock_guard<std::mutex> lock(active_move_group_mutex_);
      active_move_group_ = move_group;
    }

    publish_feedback("planning", 0, 0.02F);
    PlanOutput plan_output;
    const bool planned = planHybridTask(
      *goal,
      move_group,
      plan_output,
      [&](const std::string& stage, std::size_t segment, float progress) {
        publish_feedback(stage, segment, progress);
      },
      [&]() { return goal_handle->is_canceling(); });

    publishDisplayTrajectory(plan_output.start_state, plan_output.trajectories);

    if (!planned) {
      publishMarkers(
        plan_output.points,
        plan_output.completed_segments,
        plan_output.completed_segments,
        plan_output.frame_id,
        true);
      finish_with_error(
        plan_output.message.empty() ? "Hybrid weld planning failed." : plan_output.message,
        plan_output.failed_stage.empty() ? "planning" : plan_output.failed_stage,
        plan_output.completed_segments,
        goal_handle->is_canceling());
      return;
    }

    publishMarkers(plan_output.points, plan_output.completed_segments, noActiveSegment(), plan_output.frame_id, false);

    if (!goal->execute) {
      result->success = true;
      result->completed_segments = static_cast<uint32_t>(plan_output.completed_segments);
      result->total_segments = static_cast<uint32_t>(total_segments);
      result->best_cost = plan_output.best_cost;
      result->failed_stage.clear();
      result->message = "Hybrid weld plan succeeded; execution disabled.";
      publish_feedback("planned", total_segments, 1.0F);
      goal_handle->succeed(result);
      return;
    }

    for (std::size_t index = 0; index < plan_output.trajectories.size(); ++index) {
      if (goal_handle->is_canceling()) {
        move_group->stop();
        finish_with_error("Goal canceled during execution.", "execution", plan_output.completed_segments, true);
        return;
      }

      publish_feedback("executing", std::min(index, total_segments), 0.75F);
      const auto execute_result = move_group->execute(plan_output.trajectories[index]);
      if (execute_result != moveit::core::MoveItErrorCode::SUCCESS) {
        std::ostringstream stream;
        stream << "Execution failed at trajectory part " << index << ".";
        finish_with_error(stream.str(), "execution", plan_output.completed_segments, false);
        return;
      }
    }

    result->success = true;
    result->completed_segments = static_cast<uint32_t>(plan_output.completed_segments);
    result->total_segments = static_cast<uint32_t>(total_segments);
    result->best_cost = plan_output.best_cost;
    result->failed_stage.clear();
    result->message = "Hybrid weld task planned and executed.";
    publish_feedback("completed", total_segments, 1.0F);
    goal_handle->succeed(result);
  }

  bool planHybridTask(
    const ExecuteHybridWeldTask::Goal& goal,
    const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
    PlanOutput& output,
    const std::function<void(const std::string&, std::size_t, float)>& publish_feedback,
    const std::function<bool()>& is_canceling)
  {
    const std::string frame_id =
      goal.task.header.frame_id.empty() ? pose_reference_frame_ : goal.task.header.frame_id;
    output.frame_id = pose_reference_frame_;

    try {
      output.points = parseTaskPoints(goal, frame_id);
    } catch (const tf2::TransformException& exception) {
      output.failed_stage = "input_frame";
      output.message = "Failed to transform task points from '" + frame_id + "' to '" + pose_reference_frame_ +
                       "': " + exception.what();
      return false;
    }

    if (output.points.size() < 2) {
      output.failed_stage = "input_points";
      output.message = "At least two non-duplicate task points are required.";
      return false;
    }

    publishMarkers(output.points, 0, 0, output.frame_id, false);

    for (std::size_t index = 0; index + 1 < output.points.size(); ++index) {
      if (pointDistance(output.points[index].position, output.points[index + 1].position) < kDuplicatePointDistance) {
        output.failed_stage = "input_points";
        output.message = "Task contains duplicate or too-close adjacent points.";
        output.completed_segments = index;
        return false;
      }
    }

    auto current_state = move_group->getCurrentState(2.0);
    if (!current_state) {
      output.failed_stage = "current_state";
      output.message = "Failed to read current robot state.";
      return false;
    }
    current_state->update();
    moveit::core::robotStateToRobotStateMsg(*current_state, output.start_state);

    const auto robot_model = current_state->getRobotModel();
    const auto* joint_model_group = robot_model->getJointModelGroup(planning_group_);
    if (joint_model_group == nullptr) {
      output.failed_stage = "robot_model";
      output.message = "Planning group '" + planning_group_ + "' does not exist.";
      return false;
    }

    publish_feedback("planning_approach", 0, 0.05F);
    publishMarkers(output.points, 0, 0, output.frame_id, false);
    auto beam = planApproachToFirstPoint(
      move_group,
      *current_state,
      joint_model_group,
      output.points,
      goal.velocity_scale,
      goal.acceleration_scale,
      output.message);
    if (beam.empty()) {
      output.failed_stage = "planning_approach";
      output.completed_segments = 0;
      if (output.message.empty()) {
        output.message = "Failed to plan free-space approach to the first weld point.";
      }
      return false;
    }
    publishMarkers(output.points, 0, 0, output.frame_id, false);

    const std::size_t total_segments = output.points.size() - 1;
    for (std::size_t segment_index = 0; segment_index < total_segments; ++segment_index) {
      if (is_canceling()) {
        output.failed_stage = "canceled";
        output.message = "Goal canceled during planning.";
        output.completed_segments = segment_index;
        return false;
      }

      const float progress = static_cast<float>(0.10 + 0.80 * static_cast<double>(segment_index) /
                                                         static_cast<double>(std::max<std::size_t>(1, total_segments)));
      publish_feedback("planning_segment", segment_index, progress);
      publishMarkers(output.points, output.completed_segments, segment_index, output.frame_id, false);

      if (!output.points[segment_index].linear_to_next) {
        beam = planFreeTransitionToPoint(
          move_group,
          beam,
          joint_model_group,
          output.points,
          segment_index + 1,
          goal.velocity_scale,
          goal.acceleration_scale,
          output.message);
        if (beam.empty()) {
          output.failed_stage = "free_transition";
          output.completed_segments = segment_index;
          return false;
        }
        output.completed_segments = segment_index + 1;
        continue;
      }

      if (segment_index > 0 && !segmentsNearlyCollinear(output.points, segment_index - 1, segment_index)) {
        std::vector<BeamState> corner_beam;
        if (enable_in_place_corner_transition_) {
          corner_beam = planInPlaceCornerTransition(
            beam,
            joint_model_group,
            output.points,
            segment_index,
            goal.velocity_scale,
            goal.acceleration_scale,
            output.message);
        }

        if (corner_beam.empty()) {
          RCLCPP_WARN(
            get_logger(),
            "In-place corner transition failed at segment %zu, trying free-space fallback: %s",
            segment_index,
            output.message.c_str());
          beam = planCornerTransition(
            move_group,
            beam,
            joint_model_group,
            output.points,
            segment_index,
            goal.velocity_scale,
            goal.acceleration_scale,
            output.message);
        } else {
          beam = std::move(corner_beam);
        }

        if (beam.empty()) {
          output.failed_stage = "corner_transition";
          output.completed_segments = segment_index;
          return false;
        }
      }

      beam = planWeldSegment(
        beam,
        joint_model_group,
        output.points[segment_index].position,
        output.points[segment_index + 1].position,
        goal.velocity_scale,
        goal.acceleration_scale,
        output.message);
      if (beam.empty()) {
        output.failed_stage = "weld_segment";
        output.completed_segments = segment_index;
        return false;
      }

      output.completed_segments = segment_index + 1;
      publishMarkers(
        output.points,
        output.completed_segments,
        segment_index + 1 < total_segments ? segment_index + 1 : noActiveSegment(),
        output.frame_id,
        false);
    }

    std::sort(beam.begin(), beam.end(), [](const BeamState& lhs, const BeamState& rhs) {
      return lhs.cost < rhs.cost;
    });

    output.trajectories = beam.front().trajectories;
    output.best_cost = beam.front().cost;
    output.completed_segments = total_segments;
    output.message = "Hybrid weld planning succeeded.";
    return true;
  }

  std::vector<TaskPoint> parseTaskPoints(const ExecuteHybridWeldTask::Goal& goal,
                                         const std::string& source_frame) const
  {
    std::vector<TaskPoint> points;
    points.reserve(goal.task.points.size());

    for (const auto& input_point : goal.task.points) {
      TaskPoint point;
      point.position = transformPoint(input_point.pose.position, source_frame);
      point.linear_to_next = input_point.linear_to_next;

      if (!points.empty() && pointDistance(points.back().position, point.position) < kDuplicatePointDistance) {
        points.back().linear_to_next = point.linear_to_next;
        continue;
      }
      points.push_back(point);
    }

    if (!points.empty()) {
      points.back().linear_to_next = false;
    }
    return points;
  }

  geometry_msgs::msg::Point transformPoint(const geometry_msgs::msg::Point& point,
                                           const std::string& source_frame) const
  {
    if (source_frame.empty() || source_frame == pose_reference_frame_) {
      return point;
    }

    geometry_msgs::msg::PointStamped stamped_point;
    stamped_point.header.frame_id = source_frame;
    stamped_point.header.stamp = rclcpp::Time(0);
    stamped_point.point = point;

    const auto transformed = tf_buffer_.transform(
      stamped_point,
      pose_reference_frame_,
      tf2::durationFromSec(tf_timeout_seconds_));
    return transformed.point;
  }

  std::vector<BeamState> planApproachToFirstPoint(
    const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
    const moveit::core::RobotState& current_state,
    const moveit::core::JointModelGroup* joint_model_group,
    const std::vector<TaskPoint>& points,
    double velocity_scale,
    double acceleration_scale,
    std::string& failure_message)
  {
    (void)velocity_scale;
    (void)acceleration_scale;

    std::vector<BeamState> beam;
    const std::size_t target_beam =
      static_cast<std::size_t>(std::max(1, std::min(beam_width_, approach_beam_width_)));
    move_group->setPlanningTime(approach_planning_time_);

    if (enable_fast_pose_approach_) {
      const auto roll_samples = buildCenteredRollSamples(std::max(1, approach_roll_samples_));
      for (double roll : roll_samples) {
        if (beam.size() >= target_beam) {
          break;
        }

        const auto target_pose = makeTargetPose(points.front().position, points[1].position, points.front().position, roll);
        moveit_msgs::msg::RobotTrajectory approach_trajectory;
        moveit::core::RobotState end_state(current_state);
        if (!planToPose(move_group, current_state, target_pose, approach_trajectory, end_state)) {
          continue;
        }

        BeamState beam_state(end_state);
        beam_state.trajectories.push_back(std::move(approach_trajectory));
        beam_state.cost = free_plan_weight_ * groupJointDistance(current_state, end_state, joint_model_group) +
                          joint_limit_weight_ * jointLimitPenalty(end_state, joint_model_group) +
                          roll_distance_weight_ * angularDistance(roll, 0.0);
        beam_state.roll = roll;
        beam.push_back(std::move(beam_state));
      }
    }

    appendReachableStartCandidates(
      move_group,
      current_state,
      joint_model_group,
      points,
      approach_nullspace_samples_,
      target_beam,
      beam);

    if (beam.empty() && nullspace_samples_at_start_ > approach_nullspace_samples_) {
      appendReachableStartCandidates(
        move_group,
        current_state,
        joint_model_group,
        points,
        nullspace_samples_at_start_,
        target_beam,
        beam);
    }

    if (beam.empty()) {
      failure_message =
        "No reachable first-point approach was found. Check the input frame, first point reachability, and tool axis.";
    } else {
      std::sort(beam.begin(), beam.end(), [](const BeamState& lhs, const BeamState& rhs) {
        return lhs.cost < rhs.cost;
      });
    }
    return beam;
  }

  void appendReachableStartCandidates(
    const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
    const moveit::core::RobotState& current_state,
    const moveit::core::JointModelGroup* joint_model_group,
    const std::vector<TaskPoint>& points,
    int reseed_attempts,
    std::size_t target_beam,
    std::vector<BeamState>& beam)
  {
    auto candidates = generateStartCandidates(
      current_state,
      joint_model_group,
      points.front().position,
      points[1].position,
      reseed_attempts,
      start_reseed_distance_,
      0.0,
      false);

    std::sort(candidates.begin(), candidates.end(), [](const StateCandidate& lhs, const StateCandidate& rhs) {
      return lhs.cost < rhs.cost;
    });

    const std::size_t max_attempts =
      std::min(candidates.size(), static_cast<std::size_t>(std::max(1, max_free_plan_candidates_)));
    for (std::size_t index = 0; index < max_attempts && beam.size() < target_beam; ++index) {
      moveit_msgs::msg::RobotTrajectory approach_trajectory;
      moveit::core::RobotState end_state(current_state);
      if (!planToState(move_group, current_state, candidates[index].state, approach_trajectory, end_state)) {
        continue;
      }

      BeamState beam_state(end_state);
      beam_state.trajectories.push_back(std::move(approach_trajectory));
      beam_state.cost = candidates[index].cost +
                        free_plan_weight_ * groupJointDistance(current_state, end_state, joint_model_group);
      beam_state.roll = candidates[index].roll;
      beam.push_back(std::move(beam_state));
    }
  }

  std::vector<BeamState> planInPlaceCornerTransition(
    const std::vector<BeamState>& input_beam,
    const moveit::core::JointModelGroup* joint_model_group,
    const std::vector<TaskPoint>& points,
    std::size_t segment_index,
    double velocity_scale,
    double acceleration_scale,
    std::string& failure_message)
  {
    if (input_beam.empty() || segment_index + 1 >= points.size()) {
      failure_message = "Corner transition has no input beam or no next segment.";
      return {};
    }

    const auto& corner_point = points[segment_index].position;
    const auto& next_point = points[segment_index + 1].position;
    const int step_count = std::max(1, corner_orientation_steps_);
    const std::size_t keep_width =
      static_cast<std::size_t>(std::max(1, std::min(corner_beam_width_, beam_width_)));
    const auto roll_samples = buildCenteredRollSamples(std::max(1, corner_roll_samples_));

    planning_scene_monitor::LockedPlanningSceneRO scene(planning_scene_monitor_);
    if (!scene) {
      failure_message = "Failed to read planning scene while planning in-place corner transition.";
      return {};
    }

    auto validity_callback =
      [&](moveit::core::RobotState* state, const moveit::core::JointModelGroup* group, const double* solution) {
        moveit::core::RobotState state_copy(*state);
        state_copy.setJointGroupPositions(group, solution);
        state_copy.update();
        return state_copy.satisfiesBounds(group) &&
               !scene->isStateColliding(state_copy, planning_group_, false);
      };

    std::vector<WeldPathCandidate> final_candidates;
    for (std::size_t source_index = 0; source_index < input_beam.size(); ++source_index) {
      const auto& source = input_beam[source_index];
      const auto start_pose = currentEndEffectorPose(source.state);
      tf2::Quaternion start_orientation = toTfQuaternion(start_pose.orientation);
      start_orientation.normalize();

      for (double target_roll : roll_samples) {
        const auto target_pose = makeTargetPose(corner_point, next_point, corner_point, target_roll);
        tf2::Quaternion target_orientation = toTfQuaternion(target_pose.orientation);
        target_orientation.normalize();

        std::vector<WeldPathCandidate> active;
        WeldPathCandidate initial(source.state);
        initial.source_index = source_index;
        initial.roll = target_roll;
        initial.states.push_back(source.state);
        active.push_back(std::move(initial));

        bool roll_failed = false;
        for (int step = 1; step <= step_count; ++step) {
          const double ratio = static_cast<double>(step) / static_cast<double>(step_count);
          tf2::Quaternion step_orientation = start_orientation.slerp(target_orientation, ratio);
          step_orientation.normalize();

          geometry_msgs::msg::Pose step_pose;
          step_pose.position = corner_point;
          step_pose.orientation = toQuaternionMsg(step_orientation);

          std::vector<WeldPathCandidate> next_candidates;
          for (const auto& parent : active) {
            for (int attempt = 0; attempt <= std::max(0, corner_nullspace_samples_per_step_); ++attempt) {
              moveit::core::RobotState seed_state(parent.state);
              if (attempt > 0) {
                seed_state.setToRandomPositionsNearBy(joint_model_group, parent.state, local_reseed_distance_);
              }

              moveit::core::RobotState candidate_state(seed_state);
              const bool found_ik = candidate_state.setFromIK(
                joint_model_group,
                step_pose,
                end_effector_link_,
                ik_timeout_seconds_,
                validity_callback);
              if (!found_ik) {
                continue;
              }

              candidate_state.update();
              if (!candidate_state.satisfiesBounds(joint_model_group) ||
                  scene->isStateColliding(candidate_state, planning_group_, false)) {
                continue;
              }

              const double joint_step = groupJointDistance(parent.state, candidate_state, joint_model_group);
              if (max_corner_joint_step_ > 0.0 && joint_step > max_corner_joint_step_) {
                continue;
              }

              if (!isDistinct(candidate_state, next_candidates, joint_model_group, min_solution_distance_)) {
                continue;
              }

              WeldPathCandidate next(candidate_state);
              next.source_index = source_index;
              next.roll = target_roll;
              next.states = parent.states;
              next.states.push_back(candidate_state);
              next.incremental_cost =
                parent.incremental_cost + scoreStep(parent.state, candidate_state, joint_model_group);
              next_candidates.push_back(std::move(next));
            }
          }

          if (next_candidates.empty()) {
            roll_failed = true;
            break;
          }

          std::sort(next_candidates.begin(), next_candidates.end(), [&](const WeldPathCandidate& lhs,
                                                                        const WeldPathCandidate& rhs) {
            const double lhs_score = input_beam[lhs.source_index].cost + lhs.incremental_cost +
                                     roll_distance_weight_ * angularDistance(lhs.roll, source.roll);
            const double rhs_score = input_beam[rhs.source_index].cost + rhs.incremental_cost +
                                     roll_distance_weight_ * angularDistance(rhs.roll, source.roll);
            return lhs_score < rhs_score;
          });
          if (next_candidates.size() > keep_width) {
            next_candidates.erase(next_candidates.begin() + static_cast<std::ptrdiff_t>(keep_width),
                                  next_candidates.end());
          }
          active = std::move(next_candidates);
        }

        if (!roll_failed) {
          for (auto& candidate : active) {
            candidate.incremental_cost += roll_distance_weight_ * angularDistance(target_roll, source.roll);
            final_candidates.push_back(std::move(candidate));
          }
        }
      }
    }

    if (final_candidates.empty()) {
      failure_message = "In-place corner transition found no fixed-TCP orientation/nullspace bridge.";
      return {};
    }

    std::sort(final_candidates.begin(), final_candidates.end(), [&](const WeldPathCandidate& lhs,
                                                                    const WeldPathCandidate& rhs) {
      return input_beam[lhs.source_index].cost + lhs.incremental_cost <
             input_beam[rhs.source_index].cost + rhs.incremental_cost;
    });
    if (final_candidates.size() > keep_width) {
      final_candidates.erase(final_candidates.begin() + static_cast<std::ptrdiff_t>(keep_width),
                             final_candidates.end());
    }

    const auto robot_model = input_beam.front().state.getRobotModel();
    std::vector<BeamState> output_beam;
    output_beam.reserve(final_candidates.size());
    for (const auto& candidate : final_candidates) {
      const auto& source = input_beam[candidate.source_index];
      BeamState output_state(candidate.state);
      output_state.trajectories = source.trajectories;
      output_state.trajectories.push_back(
        makeTrajectoryFromStates(candidate.states, robot_model, velocity_scale, acceleration_scale));
      output_state.cost = source.cost + candidate.incremental_cost;
      output_state.roll = candidate.roll;
      output_beam.push_back(std::move(output_state));
    }

    return output_beam;
  }

  std::vector<BeamState> planCornerTransition(
    const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
    const std::vector<BeamState>& beam,
    const moveit::core::JointModelGroup* joint_model_group,
    const std::vector<TaskPoint>& points,
    std::size_t segment_index,
    double,
    double,
    std::string& failure_message)
  {
    auto candidates = generateTransitionCandidates(
      beam,
      joint_model_group,
      points[segment_index].position,
      points[segment_index + 1].position,
      nullspace_samples_at_start_,
      transition_reseed_distance_);

    std::sort(candidates.begin(), candidates.end(), [](const StateCandidate& lhs, const StateCandidate& rhs) {
      return lhs.cost < rhs.cost;
    });

    std::vector<BeamState> next_beam;
    move_group->setPlanningTime(transition_planning_time_);
    const std::size_t max_attempts =
      std::min(candidates.size(), static_cast<std::size_t>(std::max(1, max_free_plan_candidates_)));

    for (std::size_t index = 0; index < max_attempts && next_beam.size() < static_cast<std::size_t>(beam_width_);
         ++index) {
      const auto& parent = beam[candidates[index].parent_index];
      moveit_msgs::msg::RobotTrajectory transition_trajectory;
      moveit::core::RobotState end_state(parent.state);
      if (!planToState(move_group, parent.state, candidates[index].state, transition_trajectory, end_state)) {
        continue;
      }

      BeamState next_state(end_state);
      next_state.trajectories = parent.trajectories;
      next_state.trajectories.push_back(std::move(transition_trajectory));
      next_state.cost = candidates[index].cost +
                        free_plan_weight_ * groupJointDistance(parent.state, end_state, joint_model_group);
      next_state.roll = candidates[index].roll;
      next_beam.push_back(std::move(next_state));
    }

    if (next_beam.empty()) {
      failure_message = "Failed to freely reorient/nullspace-adjust at a weld corner.";
    }
    return next_beam;
  }

  std::vector<BeamState> planFreeTransitionToPoint(
    const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
    const std::vector<BeamState>& beam,
    const moveit::core::JointModelGroup* joint_model_group,
    const std::vector<TaskPoint>& points,
    std::size_t target_point_index,
    double,
    double,
    std::string& failure_message)
  {
    const std::size_t tangent_index =
      target_point_index + 1 < points.size() ? target_point_index : target_point_index - 1;
    auto candidates = generateTransitionCandidates(
      beam,
      joint_model_group,
      points[target_point_index].position,
      points[tangent_index + 1].position,
      nullspace_samples_at_start_,
      transition_reseed_distance_);

    std::sort(candidates.begin(), candidates.end(), [](const StateCandidate& lhs, const StateCandidate& rhs) {
      return lhs.cost < rhs.cost;
    });

    std::vector<BeamState> next_beam;
    move_group->setPlanningTime(transition_planning_time_);
    const std::size_t max_attempts =
      std::min(candidates.size(), static_cast<std::size_t>(std::max(1, max_free_plan_candidates_)));

    for (std::size_t index = 0; index < max_attempts && next_beam.size() < static_cast<std::size_t>(beam_width_);
         ++index) {
      const auto& parent = beam[candidates[index].parent_index];
      moveit_msgs::msg::RobotTrajectory transition_trajectory;
      moveit::core::RobotState end_state(parent.state);
      if (!planToState(move_group, parent.state, candidates[index].state, transition_trajectory, end_state)) {
        continue;
      }

      BeamState next_state(end_state);
      next_state.trajectories = parent.trajectories;
      next_state.trajectories.push_back(std::move(transition_trajectory));
      next_state.cost = candidates[index].cost +
                        free_plan_weight_ * groupJointDistance(parent.state, end_state, joint_model_group);
      next_state.roll = candidates[index].roll;
      next_beam.push_back(std::move(next_state));
    }

    if (next_beam.empty()) {
      failure_message = "Failed to freely transition to the next non-weld point.";
    }
    return next_beam;
  }

  std::vector<BeamState> planWeldSegment(
    const std::vector<BeamState>& input_beam,
    const moveit::core::JointModelGroup* joint_model_group,
    const geometry_msgs::msg::Point& start,
    const geometry_msgs::msg::Point& goal,
    double velocity_scale,
    double acceleration_scale,
    std::string& failure_message)
  {
    const double distance = pointDistance(start, goal);
    if (distance < kDuplicatePointDistance) {
      failure_message = "Weld segment is too short or degenerate.";
      return {};
    }

    const int step_count = std::max(1, static_cast<int>(std::ceil(distance / std::max(cartesian_step_, 1e-4))));
    std::vector<WeldPathCandidate> active;
    active.reserve(input_beam.size());
    for (std::size_t index = 0; index < input_beam.size(); ++index) {
      WeldPathCandidate candidate(input_beam[index].state);
      candidate.states.push_back(input_beam[index].state);
      candidate.incremental_cost = 0.0;
      candidate.roll = input_beam[index].roll;
      candidate.source_index = index;
      active.push_back(std::move(candidate));
    }

    planning_scene_monitor::LockedPlanningSceneRO scene(planning_scene_monitor_);
    if (!scene) {
      failure_message = "Failed to read planning scene while planning weld segment.";
      return {};
    }

    auto validity_callback =
      [&](moveit::core::RobotState* state, const moveit::core::JointModelGroup* group, const double* solution) {
        moveit::core::RobotState state_copy(*state);
        state_copy.setJointGroupPositions(group, solution);
        state_copy.update();
        return state_copy.satisfiesBounds(group) &&
               !scene->isStateColliding(state_copy, planning_group_, false);
      };

    for (int step = 1; step <= step_count; ++step) {
      const double ratio = static_cast<double>(step) / static_cast<double>(step_count);
      geometry_msgs::msg::Point interpolated;
      interpolated.x = start.x + (goal.x - start.x) * ratio;
      interpolated.y = start.y + (goal.y - start.y) * ratio;
      interpolated.z = start.z + (goal.z - start.z) * ratio;

      std::vector<WeldPathCandidate> next_candidates;
      for (const auto& parent : active) {
        const auto target_pose = makeTargetPose(start, goal, interpolated, parent.roll);
        for (int attempt = 0; attempt <= std::max(0, nullspace_samples_per_step_); ++attempt) {
          moveit::core::RobotState seed_state(parent.state);
          if (attempt > 0) {
            seed_state.setToRandomPositionsNearBy(joint_model_group, parent.state, local_reseed_distance_);
          }

          moveit::core::RobotState candidate_state(seed_state);
          const bool found_ik = candidate_state.setFromIK(
            joint_model_group,
            target_pose,
            end_effector_link_,
            ik_timeout_seconds_,
            validity_callback);

          if (!found_ik) {
            continue;
          }

          candidate_state.update();
          if (!candidate_state.satisfiesBounds(joint_model_group) ||
              scene->isStateColliding(candidate_state, planning_group_, false)) {
            continue;
          }

          const double step_distance = groupJointDistance(parent.state, candidate_state, joint_model_group);
          if (max_joint_step_ > 0.0 && step_distance > max_joint_step_) {
            continue;
          }

          if (!isDistinct(candidate_state, next_candidates, joint_model_group, min_solution_distance_)) {
            continue;
          }

          WeldPathCandidate next(candidate_state);
          next.states = parent.states;
          next.states.push_back(candidate_state);
          next.source_index = parent.source_index;
          next.roll = parent.roll;
          next.incremental_cost =
            parent.incremental_cost + scoreStep(parent.state, candidate_state, joint_model_group);
          next_candidates.push_back(std::move(next));
        }
      }

      if (next_candidates.empty()) {
        std::ostringstream stream;
        stream << "Weld segment failed at Cartesian interpolation step " << step << "/" << step_count << ".";
        failure_message = stream.str();
        return {};
      }

      std::sort(next_candidates.begin(), next_candidates.end(), [&](const WeldPathCandidate& lhs,
                                                                    const WeldPathCandidate& rhs) {
        const double lhs_score = input_beam[lhs.source_index].cost + lhs.incremental_cost;
        const double rhs_score = input_beam[rhs.source_index].cost + rhs.incremental_cost;
        return lhs_score < rhs_score;
      });

      if (next_candidates.size() > static_cast<std::size_t>(beam_width_)) {
        next_candidates.erase(next_candidates.begin() + static_cast<std::ptrdiff_t>(beam_width_),
                              next_candidates.end());
      }
      active = std::move(next_candidates);
    }

    std::vector<BeamState> output_beam;
    output_beam.reserve(active.size());
    const auto robot_model = input_beam.front().state.getRobotModel();
    for (const auto& path : active) {
      const auto& source = input_beam[path.source_index];
      BeamState output_state(path.state);
      output_state.trajectories = source.trajectories;
      output_state.trajectories.push_back(
        makeTrajectoryFromStates(path.states, robot_model, velocity_scale, acceleration_scale));
      output_state.cost = source.cost + path.incremental_cost;
      output_state.roll = path.roll;
      output_beam.push_back(std::move(output_state));
    }

    std::sort(output_beam.begin(), output_beam.end(), [](const BeamState& lhs, const BeamState& rhs) {
      return lhs.cost < rhs.cost;
    });
    if (output_beam.size() > static_cast<std::size_t>(beam_width_)) {
      output_beam.erase(output_beam.begin() + static_cast<std::ptrdiff_t>(beam_width_), output_beam.end());
    }
    return output_beam;
  }

  std::vector<StateCandidate> generateStartCandidates(
    const moveit::core::RobotState& seed_state,
    const moveit::core::JointModelGroup* joint_model_group,
    const geometry_msgs::msg::Point& start,
    const geometry_msgs::msg::Point& next,
    int reseed_attempts,
    double reseed_distance,
    double preferred_roll,
    bool use_preferred_roll) const
  {
    std::vector<StateCandidate> candidates;
    const auto roll_samples = buildCenteredRollSamples(std::max(1, roll_samples_));

    planning_scene_monitor::LockedPlanningSceneRO scene(planning_scene_monitor_);
    if (!scene) {
      return candidates;
    }

    auto validity_callback =
      [&](moveit::core::RobotState* state, const moveit::core::JointModelGroup* group, const double* solution) {
        moveit::core::RobotState state_copy(*state);
        state_copy.setJointGroupPositions(group, solution);
        state_copy.update();
        return state_copy.satisfiesBounds(group) &&
               !scene->isStateColliding(state_copy, planning_group_, false);
      };

    for (double roll : roll_samples) {
      const auto pose = makeTargetPose(start, next, start, roll);
      for (int attempt = 0; attempt <= std::max(0, reseed_attempts); ++attempt) {
        moveit::core::RobotState candidate_state(seed_state);
        if (attempt > 0) {
          if (attempt % 4 == 0) {
            candidate_state.setToRandomPositions(joint_model_group);
          } else {
            candidate_state.setToRandomPositionsNearBy(joint_model_group, seed_state, reseed_distance);
          }
        }

        const bool found_ik = candidate_state.setFromIK(
          joint_model_group,
          pose,
          end_effector_link_,
          ik_timeout_seconds_,
          validity_callback);
        if (!found_ik) {
          continue;
        }

        candidate_state.update();
        if (!candidate_state.satisfiesBounds(joint_model_group) ||
            scene->isStateColliding(candidate_state, planning_group_, false)) {
          continue;
        }

        if (!isDistinct(candidate_state, candidates, joint_model_group, min_solution_distance_)) {
          continue;
        }

        StateCandidate candidate(candidate_state);
        candidate.roll = roll;
        candidate.cost = joint_distance_weight_ * groupJointDistance(seed_state, candidate_state, joint_model_group) +
                         joint_limit_weight_ * jointLimitPenalty(candidate_state, joint_model_group);
        if (use_preferred_roll) {
          candidate.cost += roll_distance_weight_ * angularDistance(roll, preferred_roll);
        } else {
          candidate.cost += roll_distance_weight_ * angularDistance(roll, 0.0);
        }
        candidates.push_back(std::move(candidate));
      }
    }

    return candidates;
  }

  std::vector<StateCandidate> generateTransitionCandidates(
    const std::vector<BeamState>& beam,
    const moveit::core::JointModelGroup* joint_model_group,
    const geometry_msgs::msg::Point& start,
    const geometry_msgs::msg::Point& next,
    int reseed_attempts,
    double reseed_distance) const
  {
    std::vector<StateCandidate> candidates;
    const auto roll_samples = buildCenteredRollSamples(std::max(1, roll_samples_));

    planning_scene_monitor::LockedPlanningSceneRO scene(planning_scene_monitor_);
    if (!scene) {
      return candidates;
    }

    auto validity_callback =
      [&](moveit::core::RobotState* state, const moveit::core::JointModelGroup* group, const double* solution) {
        moveit::core::RobotState state_copy(*state);
        state_copy.setJointGroupPositions(group, solution);
        state_copy.update();
        return state_copy.satisfiesBounds(group) &&
               !scene->isStateColliding(state_copy, planning_group_, false);
      };

    for (std::size_t parent_index = 0; parent_index < beam.size(); ++parent_index) {
      const auto& parent = beam[parent_index];
      for (double roll : roll_samples) {
        const auto pose = makeTargetPose(start, next, start, roll);
        for (int attempt = 0; attempt <= std::max(0, reseed_attempts); ++attempt) {
          moveit::core::RobotState candidate_state(parent.state);
          if (attempt > 0) {
            candidate_state.setToRandomPositionsNearBy(joint_model_group, parent.state, reseed_distance);
          }

          const bool found_ik = candidate_state.setFromIK(
            joint_model_group,
            pose,
            end_effector_link_,
            ik_timeout_seconds_,
            validity_callback);
          if (!found_ik) {
            continue;
          }

          candidate_state.update();
          if (!candidate_state.satisfiesBounds(joint_model_group) ||
              scene->isStateColliding(candidate_state, planning_group_, false)) {
            continue;
          }

          if (!isDistinct(candidate_state, candidates, joint_model_group, min_solution_distance_)) {
            continue;
          }

          StateCandidate candidate(candidate_state);
          candidate.parent_index = parent_index;
          candidate.roll = roll;
          candidate.cost = parent.cost +
                           joint_distance_weight_ * groupJointDistance(parent.state, candidate_state, joint_model_group) +
                           roll_distance_weight_ * angularDistance(roll, parent.roll) +
                           joint_limit_weight_ * jointLimitPenalty(candidate_state, joint_model_group);
          candidates.push_back(std::move(candidate));
        }
      }
    }

    return candidates;
  }

  bool planToState(
    const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
    const moveit::core::RobotState& start_state,
    const moveit::core::RobotState& goal_state,
    moveit_msgs::msg::RobotTrajectory& trajectory,
    moveit::core::RobotState& end_state) const
  {
    move_group->clearPoseTargets();
    move_group->setStartState(start_state);
    if (!move_group->setJointValueTarget(goal_state)) {
      return false;
    }

    mgi::MoveGroupInterface::Plan plan;
    const auto plan_result = move_group->plan(plan);
    if (plan_result != moveit::core::MoveItErrorCode::SUCCESS) {
      return false;
    }

    end_state = start_state;
    if (!applyTrajectoryEndpointToState(plan.trajectory, end_state)) {
      return false;
    }

    trajectory = std::move(plan.trajectory);
    return true;
  }

  bool planToPose(
    const std::shared_ptr<mgi::MoveGroupInterface>& move_group,
    const moveit::core::RobotState& start_state,
    const geometry_msgs::msg::Pose& target_pose,
    moveit_msgs::msg::RobotTrajectory& trajectory,
    moveit::core::RobotState& end_state) const
  {
    move_group->clearPoseTargets();
    move_group->setStartState(start_state);
    move_group->setGoalPositionTolerance(pose_goal_tolerance_);
    move_group->setGoalOrientationTolerance(orientation_goal_tolerance_);
    move_group->setPoseTarget(target_pose, end_effector_link_);

    mgi::MoveGroupInterface::Plan plan;
    const auto plan_result = move_group->plan(plan);
    move_group->clearPoseTargets();
    if (plan_result != moveit::core::MoveItErrorCode::SUCCESS) {
      return false;
    }

    end_state = start_state;
    if (!applyTrajectoryEndpointToState(plan.trajectory, end_state)) {
      return false;
    }

    const auto reached_pose = currentEndEffectorPose(end_state);
    if (pointDistance(reached_pose.position, target_pose.position) > pose_goal_tolerance_ * 4.0 ||
        quaternionAngularDistance(reached_pose.orientation, target_pose.orientation) > orientation_goal_tolerance_ * 4.0) {
      return false;
    }

    trajectory = std::move(plan.trajectory);
    return true;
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

  moveit_msgs::msg::RobotTrajectory makeTrajectoryFromStates(
    const std::vector<moveit::core::RobotState>& states,
    const moveit::core::RobotModelConstPtr& robot_model,
    double velocity_scale,
    double acceleration_scale) const
  {
    robot_trajectory::RobotTrajectory trajectory(robot_model, planning_group_);
    for (std::size_t index = 0; index < states.size(); ++index) {
      trajectory.addSuffixWayPoint(states[index], index == 0 ? 0.0 : weld_point_duration_);
    }

    trajectory_processing::TimeOptimalTrajectoryGeneration time_parameterization;
    const bool timed = time_parameterization.computeTimeStamps(
      trajectory,
      clamp(velocity_scale, 0.01, 1.0),
      clamp(acceleration_scale, 0.01, 1.0));
    if (!timed) {
      for (std::size_t index = 0; index < trajectory.getWayPointCount(); ++index) {
        trajectory.setWayPointDurationFromPrevious(index, index == 0 ? 0.0 : weld_point_duration_);
      }
    }

    moveit_msgs::msg::RobotTrajectory message;
    trajectory.getRobotTrajectoryMsg(message);
    return message;
  }

  geometry_msgs::msg::Pose makeTargetPose(const geometry_msgs::msg::Point& segment_start,
                                          const geometry_msgs::msg::Point& segment_end,
                                          const geometry_msgs::msg::Point& target_point,
                                          double roll) const
  {
    tf2::Vector3 tangent = toVector(segment_end) - toVector(segment_start);
    if (tangent.length2() < kTinyValue) {
      tangent = tf2::Vector3(1.0, 0.0, 0.0);
    }
    tangent.normalize();

    const tf2::Quaternion base_orientation = buildBaseOrientation(tangent);

    tf2::Quaternion local_roll;
    local_roll.setRPY(roll, 0.0, 0.0);
    local_roll.normalize();

    tf2::Quaternion orientation = base_orientation * local_roll * tool_offset_;
    orientation.normalize();

    geometry_msgs::msg::Pose pose;
    pose.position = target_point;
    pose.orientation = toQuaternionMsg(orientation);
    return pose;
  }

  tf2::Quaternion buildBaseOrientation(const tf2::Vector3& tangent) const
  {
    tf2::Vector3 x_axis = tangent.normalized();
    tf2::Vector3 reference = normalizedOrFallback(orientation_reference_axis_, tf2::Vector3(0.0, 0.0, -1.0));
    if (std::abs(x_axis.dot(reference)) > 0.95) {
      reference = tf2::Vector3(0.0, 1.0, 0.0);
    }
    if (std::abs(x_axis.dot(reference)) > 0.95) {
      reference = tf2::Vector3(1.0, 0.0, 0.0);
    }

    const tf2::Vector3 y_axis = reference.cross(x_axis).normalized();
    const tf2::Vector3 z_axis = x_axis.cross(y_axis).normalized();

    tf2::Matrix3x3 rotation(
      x_axis.x(), y_axis.x(), z_axis.x(),
      x_axis.y(), y_axis.y(), z_axis.y(),
      x_axis.z(), y_axis.z(), z_axis.z());

    tf2::Quaternion quaternion;
    rotation.getRotation(quaternion);
    quaternion.normalize();
    return quaternion;
  }

  bool segmentsNearlyCollinear(const std::vector<TaskPoint>& points,
                               std::size_t previous_segment,
                               std::size_t current_segment) const
  {
    tf2::Vector3 previous = toVector(points[previous_segment + 1].position) - toVector(points[previous_segment].position);
    tf2::Vector3 current = toVector(points[current_segment + 1].position) - toVector(points[current_segment].position);
    if (previous.length2() < kTinyValue || current.length2() < kTinyValue) {
      return false;
    }
    previous.normalize();
    current.normalize();
    return previous.dot(current) > 0.999;
  }

  geometry_msgs::msg::Pose currentEndEffectorPose(const moveit::core::RobotState& state) const
  {
    moveit::core::RobotState state_copy(state);
    state_copy.update();
    const Eigen::Isometry3d& transform = state_copy.getGlobalLinkTransform(end_effector_link_);

    geometry_msgs::msg::Pose pose;
    pose.position.x = transform.translation().x();
    pose.position.y = transform.translation().y();
    pose.position.z = transform.translation().z();

    const Eigen::Quaterniond quaternion(transform.linear());
    pose.orientation.x = quaternion.x();
    pose.orientation.y = quaternion.y();
    pose.orientation.z = quaternion.z();
    pose.orientation.w = quaternion.w();
    return pose;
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

  double gantryDistance(const moveit::core::RobotState& lhs,
                        const moveit::core::RobotState& rhs,
                        const moveit::core::JointModelGroup* joint_model_group) const
  {
    std::vector<double> lhs_values;
    std::vector<double> rhs_values;
    lhs.copyJointGroupPositions(joint_model_group, lhs_values);
    rhs.copyJointGroupPositions(joint_model_group, rhs_values);
    const auto& variable_names = joint_model_group->getVariableNames();

    double distance = 0.0;
    for (std::size_t index = 0; index < std::min(variable_names.size(), lhs_values.size()); ++index) {
      if (variable_names[index].find("gantry") != std::string::npos ||
          variable_names[index].find("base_") != std::string::npos) {
        distance += std::abs(lhs_values[index] - rhs_values[index]);
      }
    }
    return distance;
  }

  double jointLimitPenalty(const moveit::core::RobotState& state,
                           const moveit::core::JointModelGroup* joint_model_group) const
  {
    const auto [distance, joint_model] = state.getMinDistanceToPositionBounds(joint_model_group);
    (void)joint_model;
    if (!std::isfinite(distance)) {
      return 0.0;
    }
    return 1.0 / std::max(0.02, distance);
  }

  double scoreStep(const moveit::core::RobotState& previous,
                   const moveit::core::RobotState& current,
                   const moveit::core::JointModelGroup* joint_model_group) const
  {
    return joint_distance_weight_ * groupJointDistance(previous, current, joint_model_group) +
           gantry_motion_weight_ * gantryDistance(previous, current, joint_model_group) +
           joint_limit_weight_ * jointLimitPenalty(current, joint_model_group);
  }

  bool isDistinct(const moveit::core::RobotState& state,
                  const std::vector<StateCandidate>& candidates,
                  const moveit::core::JointModelGroup* joint_model_group,
                  double min_distance) const
  {
    for (const auto& candidate : candidates) {
      if (groupJointDistance(state, candidate.state, joint_model_group) < min_distance) {
        return false;
      }
    }
    return true;
  }

  bool isDistinct(const moveit::core::RobotState& state,
                  const std::vector<WeldPathCandidate>& candidates,
                  const moveit::core::JointModelGroup* joint_model_group,
                  double min_distance) const
  {
    for (const auto& candidate : candidates) {
      if (groupJointDistance(state, candidate.state, joint_model_group) < min_distance) {
        return false;
      }
    }
    return true;
  }

  void publishDisplayTrajectory(const moveit_msgs::msg::RobotState& start_state,
                                const std::vector<moveit_msgs::msg::RobotTrajectory>& trajectories) const
  {
    moveit_msgs::msg::DisplayTrajectory display;
    display.trajectory_start = start_state;
    display.trajectory = trajectories;
    display_trajectory_pub_->publish(display);
  }

  void publishMarkers(const std::vector<TaskPoint>& points,
                      std::size_t completed_segments,
                      std::size_t active_segment,
                      std::string frame_id,
                      bool failed) const
  {
    if (frame_id.empty()) {
      frame_id = pose_reference_frame_;
    }

    visualization_msgs::msg::MarkerArray marker_array;

    visualization_msgs::msg::Marker clear_marker;
    clear_marker.header.frame_id = frame_id;
    clear_marker.header.stamp = now();
    clear_marker.ns = "hybrid_weld";
    clear_marker.id = 0;
    clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
    marker_array.markers.push_back(clear_marker);

    visualization_msgs::msg::Marker line_strip;
    line_strip.header = clear_marker.header;
    line_strip.ns = "hybrid_weld";
    line_strip.id = 1;
    line_strip.type = visualization_msgs::msg::Marker::LINE_STRIP;
    line_strip.action = visualization_msgs::msg::Marker::ADD;
    line_strip.scale.x = 0.01;
    line_strip.color.r = 0.1f;
    line_strip.color.g = 0.9f;
    line_strip.color.b = 0.65f;
    line_strip.color.a = 1.0f;
    for (const auto& point : points) {
      line_strip.points.push_back(point.position);
    }
    marker_array.markers.push_back(line_strip);

    for (std::size_t index = 0; index < points.size(); ++index) {
      visualization_msgs::msg::Marker sphere;
      sphere.header = clear_marker.header;
      sphere.ns = "hybrid_weld";
      sphere.id = static_cast<int>(10 + index);
      sphere.type = visualization_msgs::msg::Marker::SPHERE;
      sphere.action = visualization_msgs::msg::Marker::ADD;
      sphere.pose.position = points[index].position;
      sphere.pose.orientation.w = 1.0;
      sphere.scale.x = 0.035;
      sphere.scale.y = 0.035;
      sphere.scale.z = 0.035;
      const bool has_active = active_segment != noActiveSegment();
      const bool active = has_active && (index == active_segment || index == active_segment + 1);
      const bool completed = has_active ? index < completed_segments : index <= completed_segments;
      if (failed && active) {
        sphere.color.r = 0.95f;
        sphere.color.g = 0.05f;
        sphere.color.b = 0.05f;
      } else if (active) {
        sphere.color.r = 1.0f;
        sphere.color.g = 0.78f;
        sphere.color.b = 0.05f;
      } else if (completed) {
        sphere.color.r = 0.05f;
        sphere.color.g = 0.65f;
        sphere.color.b = 0.25f;
      } else {
        sphere.color.r = 0.9f;
        sphere.color.g = 0.35f;
        sphere.color.b = 0.1f;
      }
      sphere.color.a = 0.9f;
      marker_array.markers.push_back(sphere);
    }

    marker_pub_->publish(marker_array);
  }

  static double clamp(double value, double min_value, double max_value)
  {
    return std::max(min_value, std::min(value, max_value));
  }

  static std::size_t noActiveSegment()
  {
    return std::numeric_limits<std::size_t>::max();
  }

  rclcpp_action::Server<ExecuteHybridWeldTask>::SharedPtr action_server_;
  rclcpp::Publisher<moveit_msgs::msg::DisplayTrajectory>::SharedPtr display_trajectory_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::TimerBase::SharedPtr init_timer_;
  planning_scene_monitor::PlanningSceneMonitorPtr planning_scene_monitor_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  std::mutex execution_mutex_;
  std::mutex active_move_group_mutex_;
  std::shared_ptr<mgi::MoveGroupInterface> active_move_group_;
  std::atomic_bool busy_{ false };

  std::string planning_group_;
  std::string end_effector_link_;
  std::string robot_description_param_;
  std::string pose_reference_frame_;
  std::string action_name_;
  std::string output_trajectory_topic_;
  std::string output_marker_topic_;

  double cartesian_step_;
  int beam_width_;
  int roll_samples_;
  int approach_roll_samples_;
  int approach_beam_width_;
  int approach_nullspace_samples_;
  int corner_roll_samples_;
  int corner_orientation_steps_;
  int corner_nullspace_samples_per_step_;
  int corner_beam_width_;
  int nullspace_samples_per_step_;
  int nullspace_samples_at_start_;
  double local_reseed_distance_;
  double start_reseed_distance_;
  double transition_reseed_distance_;
  double ik_timeout_seconds_;
  double approach_planning_time_;
  double transition_planning_time_;
  int max_free_plan_candidates_;
  double max_joint_step_;
  double max_corner_joint_step_;
  double min_solution_distance_;
  double weld_point_duration_;

  double joint_distance_weight_;
  double gantry_motion_weight_;
  double joint_limit_weight_;
  double roll_distance_weight_;
  double free_plan_weight_;
  double pose_goal_tolerance_;
  double orientation_goal_tolerance_;
  double tf_timeout_seconds_;
  bool enable_fast_pose_approach_;
  bool enable_in_place_corner_transition_;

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

    auto node = std::make_shared<HybridWeldTaskServerNode>(options);
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();
  } catch (const std::exception& exception) {
    RCLCPP_FATAL(rclcpp::get_logger("hybrid_weld_task_server_node"), "node startup failed: %s", exception.what());
    rclcpp::shutdown();
    return 1;
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("hybrid_weld_task_server_node"), "node startup failed: unknown exception");
    rclcpp::shutdown();
    return 1;
  }

  rclcpp::shutdown();
  return 0;
}
