#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>
#include <moveit/planning_scene_monitor/planning_scene_monitor.hpp>
#include <moveit/robot_state/conversions.hpp>
#include <moveit_msgs/msg/display_trajectory.hpp>
#include <proj/weld_pose_sampler.hpp>
#include <proj/weld_strategy_planner.hpp>
#include <proj_interfaces/action/execute_hybrid_weld_task.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/color_rgba.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker_array.hpp>

#if __has_include(<tf2_geometry_msgs/tf2_geometry_msgs.hpp>)
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#else
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#endif

namespace mgi = moveit::planning_interface;

namespace
{
constexpr std::size_t kNoActiveSegment = std::numeric_limits<std::size_t>::max();

template <typename T>
T declareOrGet(rclcpp::Node& node, const std::string& name, const T& default_value)
{
  if (node.has_parameter(name)) {
    return node.get_parameter(name).get_value<T>();
  }
  return node.declare_parameter<T>(name, default_value);
}

std_msgs::msg::ColorRGBA color(float red, float green, float blue, float alpha = 1.0F)
{
  std_msgs::msg::ColorRGBA value;
  value.r = red;
  value.g = green;
  value.b = blue;
  value.a = alpha;
  return value;
}

geometry_msgs::msg::Quaternion orientationWithLocalOffset(const geometry_msgs::msg::Quaternion& orientation,
                                                          double roll,
                                                          double pitch,
                                                          double yaw)
{
  tf2::Quaternion base(orientation.x, orientation.y, orientation.z, orientation.w);
  tf2::Quaternion offset;
  offset.setRPY(roll, pitch, yaw);
  tf2::Quaternion result = base * offset;
  result.normalize();

  geometry_msgs::msg::Quaternion message;
  message.x = result.x();
  message.y = result.y();
  message.z = result.z();
  message.w = result.w();
  return message;
}
}  // namespace

class WeldStrategyPlannerNode : public rclcpp::Node
{
public:
  using ExecuteHybridWeldTask = proj_interfaces::action::ExecuteHybridWeldTask;
  using GoalHandle = rclcpp_action::ServerGoalHandle<ExecuteHybridWeldTask>;

  explicit WeldStrategyPlannerNode(const rclcpp::NodeOptions& options)
    : Node("weld_strategy_planner_node", options)
    , tf_buffer_(get_clock())
    , tf_listener_(tf_buffer_)
  {
    config_.planning_group = "whole";
    config_.end_effector_link = declareOrGet<std::string>(*this, "end_effector_link", "eef");
    config_.base_frame = declareOrGet<std::string>(*this, "base_frame", "base_link");
    robot_description_param_ = declareOrGet<std::string>(*this, "robot_description_param", "robot_description");
    action_name_ = declareOrGet<std::string>(*this, "action_name", "execute_weld_strategy_task");
    output_trajectory_topic_ =
      declareOrGet<std::string>(*this, "output_trajectory_topic", "/display_planned_path");
    output_marker_topic_ = declareOrGet<std::string>(*this, "output_marker_topic", "/hybrid_weld_markers");
    tf_timeout_seconds_ = declareOrGet<double>(*this, "tf_timeout_seconds", 0.25);

    config_.tcp_sample_step = declareOrGet<double>(*this, "tcp_sample_step", config_.tcp_sample_step);
    config_.ik_timeout = declareOrGet<double>(*this, "ik_timeout", config_.ik_timeout);
    config_.max_candidates_per_layer =
      declareOrGet<int>(*this, "max_candidates_per_layer", config_.max_candidates_per_layer);
    config_.ik_attempts_per_pose = declareOrGet<int>(*this, "ik_attempts_per_pose", config_.ik_attempts_per_pose);
    config_.random_seed_distance = declareOrGet<double>(*this, "random_seed_distance", config_.random_seed_distance);
    config_.roll_samples = declareOrGet<std::vector<double>>(*this, "roll_samples", config_.roll_samples);
    config_.work_angle_samples =
      declareOrGet<std::vector<double>>(*this, "work_angle_samples", config_.work_angle_samples);
    config_.travel_angle_samples =
      declareOrGet<std::vector<double>>(*this, "travel_angle_samples", config_.travel_angle_samples);
    config_.stickout_samples = declareOrGet<std::vector<double>>(*this, "stickout_samples", config_.stickout_samples);
    config_.orientation_reference_axis =
      declareOrGet<std::vector<double>>(*this, "orientation_reference_axis", config_.orientation_reference_axis);
    config_.tool_rpy_offset = declareOrGet<std::vector<double>>(*this, "tool_rpy_offset", config_.tool_rpy_offset);
    config_.max_joint_interpolation_step =
      declareOrGet<double>(*this, "max_joint_interpolation_step", config_.max_joint_interpolation_step);
    config_.max_tcp_line_error = declareOrGet<double>(*this, "max_tcp_line_error", config_.max_tcp_line_error);
    config_.max_orientation_error = declareOrGet<double>(*this, "max_orientation_error", config_.max_orientation_error);
    config_.max_edge_joint_distance =
      declareOrGet<double>(*this, "max_edge_joint_distance", config_.max_edge_joint_distance);
    config_.joint_distance_weight = declareOrGet<double>(*this, "joint_distance_weight", config_.joint_distance_weight);
    config_.pose_preference_weight =
      declareOrGet<double>(*this, "pose_preference_weight", config_.pose_preference_weight);
    config_.joint_limit_weight = declareOrGet<double>(*this, "joint_limit_weight", config_.joint_limit_weight);
    config_.fallback_retreat_distance =
      declareOrGet<double>(*this, "fallback_retreat_distance", config_.fallback_retreat_distance);
    config_.approach_planning_time =
      declareOrGet<double>(*this, "approach_planning_time", config_.approach_planning_time);
    config_.transfer_planning_time =
      declareOrGet<double>(*this, "transfer_planning_time", config_.transfer_planning_time);
    config_.max_approach_targets = declareOrGet<int>(*this, "max_approach_targets", config_.max_approach_targets);
    config_.max_approach_attempts = declareOrGet<int>(*this, "max_approach_attempts", config_.max_approach_attempts);
    config_.approach_position_tolerance =
      declareOrGet<double>(*this, "approach_position_tolerance", config_.approach_position_tolerance);
    config_.approach_orientation_tolerance =
      declareOrGet<double>(*this, "approach_orientation_tolerance", config_.approach_orientation_tolerance);
    config_.enable_graph_first_strategy =
      declareOrGet<bool>(*this, "enable_graph_first_strategy", config_.enable_graph_first_strategy);
    config_.enable_descartes_light = declareOrGet<bool>(*this, "enable_descartes_light", config_.enable_descartes_light);
    config_.enable_slow_ompl_fallback =
      declareOrGet<bool>(*this, "enable_slow_ompl_fallback", config_.enable_slow_ompl_fallback);
    config_.enable_segmented_fallback =
      declareOrGet<bool>(*this, "enable_segmented_fallback", config_.enable_segmented_fallback);
    config_.descartes_threads = declareOrGet<int>(*this, "descartes_threads", config_.descartes_threads);

    display_trajectory_pub_ = create_publisher<moveit_msgs::msg::DisplayTrajectory>(output_trajectory_topic_, 10);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      output_marker_topic_, rclcpp::QoS(10).transient_local());

    action_server_ = rclcpp_action::create_server<ExecuteHybridWeldTask>(
      this,
      action_name_,
      std::bind(&WeldStrategyPlannerNode::handleGoal, this, std::placeholders::_1, std::placeholders::_2),
      std::bind(&WeldStrategyPlannerNode::handleCancel, this, std::placeholders::_1),
      std::bind(&WeldStrategyPlannerNode::handleAccepted, this, std::placeholders::_1));

    init_timer_ = create_wall_timer(
      std::chrono::milliseconds(250), std::bind(&WeldStrategyPlannerNode::initializeMoveIt, this));

    RCLCPP_INFO(
      get_logger(),
      "WeldStrategyPlanner action server ready: action=%s group=whole eef=%s base_frame=%s",
      action_name_.c_str(),
      config_.end_effector_link.c_str(),
      config_.base_frame.c_str());
  }

private:
  void initializeMoveIt()
  {
    if (planning_scene_monitor_) {
      init_timer_->cancel();
      return;
    }

    auto node = shared_from_this();
    planning_scene_monitor_ = std::make_shared<planning_scene_monitor::PlanningSceneMonitor>(
      node, robot_description_param_, "weld_strategy_planner_scene");

    if (!planning_scene_monitor_->getPlanningScene()) {
      planning_scene_monitor_.reset();
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "Waiting for MoveIt planning scene...");
      return;
    }

    planning_scene_monitor_->startSceneMonitor();
    planning_scene_monitor_->startWorldGeometryMonitor();
    planning_scene_monitor_->startStateMonitor();
    init_timer_->cancel();
    RCLCPP_INFO(get_logger(), "PlanningSceneMonitor is ready for WeldStrategyPlanner.");
  }

  rclcpp_action::GoalResponse handleGoal(const rclcpp_action::GoalUUID&,
                                         std::shared_ptr<const ExecuteHybridWeldTask::Goal> goal)
  {
    bool expected = false;
    if (!busy_.compare_exchange_strong(expected, true)) {
      RCLCPP_WARN(get_logger(), "Rejecting weld strategy goal because another goal is active.");
      return rclcpp_action::GoalResponse::REJECT;
    }

    if (goal->task.points.size() < 2) {
      busy_.store(false);
      RCLCPP_WARN(get_logger(), "Rejecting weld strategy goal: at least two task points are required.");
      return rclcpp_action::GoalResponse::REJECT;
    }

    return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
  }

  rclcpp_action::CancelResponse handleCancel(const std::shared_ptr<GoalHandle>&)
  {
    std::lock_guard<std::mutex> lock(active_move_group_mutex_);
    if (active_move_group_) {
      active_move_group_->stop();
    }
    return rclcpp_action::CancelResponse::ACCEPT;
  }

  void handleAccepted(const std::shared_ptr<GoalHandle>& goal_handle)
  {
    std::thread([this, goal_handle]() { execute(goal_handle); }).detach();
  }

  std::shared_ptr<mgi::MoveGroupInterface> createMoveGroup() const
  {
    auto non_const_this = const_cast<WeldStrategyPlannerNode*>(this);
    auto node_handle = std::shared_ptr<rclcpp::Node>(non_const_this, [](rclcpp::Node*) {});
    auto move_group = std::make_shared<mgi::MoveGroupInterface>(node_handle, "whole");
    move_group->setPoseReferenceFrame(config_.base_frame);
    move_group->setEndEffectorLink(config_.end_effector_link);
    return move_group;
  }

  void execute(const std::shared_ptr<GoalHandle>& goal_handle)
  {
    std::lock_guard<std::mutex> execution_lock(execution_mutex_);
    const auto goal = goal_handle->get_goal();
    const std::size_t total_segments = goal->task.points.size() - 1;

    auto reset_guard = std::shared_ptr<void>(nullptr, [this](void*) {
      {
        std::lock_guard<std::mutex> lock(active_move_group_mutex_);
        active_move_group_.reset();
      }
      busy_.store(false);
    });

    auto result = std::make_shared<ExecuteHybridWeldTask::Result>();
    auto feedback = std::make_shared<ExecuteHybridWeldTask::Feedback>();
    auto publish_feedback = [&](const std::string& stage, std::size_t segment, float progress) {
      feedback->stage = stage;
      feedback->current_segment = static_cast<uint32_t>(segment);
      feedback->total_segments = static_cast<uint32_t>(total_segments);
      feedback->progress = progress;
      goal_handle->publish_feedback(feedback);
    };

    if (!planning_scene_monitor_) {
      finish(goal_handle, result, false, 0, total_segments, "initialization", "PlanningSceneMonitor is not ready.");
      return;
    }

    std::vector<geometry_msgs::msg::Pose> display_poses;
    std::vector<geometry_msgs::msg::Point> points;
    try {
      points = transformTaskPoints(*goal, display_poses);
    } catch (const tf2::TransformException& exception) {
      finish(goal_handle, result, false, 0, total_segments, "input_frame", exception.what());
      return;
    }

    publishMarkers(points, display_poses, 0, 0, false, {});
    publish_feedback("planning", 0, 0.02F);

    auto move_group = createMoveGroup();
    move_group->setMaxVelocityScalingFactor(std::clamp(goal->velocity_scale, 0.01, 1.0));
    move_group->setMaxAccelerationScalingFactor(std::clamp(goal->acceleration_scale, 0.01, 1.0));
    {
      std::lock_guard<std::mutex> lock(active_move_group_mutex_);
      active_move_group_ = move_group;
    }

    auto current_state = move_group->getCurrentState(2.0);
    if (!current_state) {
      finish(goal_handle, result, false, 0, total_segments, "current_state", "Could not read current robot state.");
      return;
    }
    current_state->update();

    const auto robot_model = current_state->getRobotModel();
    const auto* joint_model_group = robot_model->getJointModelGroup("whole");
    if (joint_model_group == nullptr) {
      finish(goal_handle, result, false, 0, total_segments, "robot_model", "Planning group 'whole' does not exist.");
      return;
    }

    planning_scene::PlanningScenePtr planning_scene;
    {
      planning_scene_monitor::LockedPlanningSceneRO locked_scene(planning_scene_monitor_);
      if (!locked_scene) {
        finish(goal_handle, result, false, 0, total_segments, "planning_scene", "Could not lock planning scene.");
        return;
      }
      planning_scene = locked_scene->diff();
      planning_scene->decoupleParent();
    }

    config_.velocity_scale = std::clamp(goal->velocity_scale, 0.01, 1.0);
    config_.acceleration_scale = std::clamp(goal->acceleration_scale, 0.01, 1.0);
    proj::WeldStrategyPlanner planner(config_, robot_model, joint_model_group);

    publish_feedback("strategy_search", 0, 0.08F);
    const auto strategy_start_time = std::chrono::steady_clock::now();
    RCLCPP_INFO(
      get_logger(),
      "Weld strategy search started: segments=%zu graph_first=%s descartes_light=%s slow_ompl_fallback=%s",
      total_segments,
      config_.enable_graph_first_strategy ? "true" : "false",
      config_.enable_descartes_light ? "true" : "false",
      config_.enable_slow_ompl_fallback ? "true" : "false");
    auto plan_result = planner.planHybridTask(points, *current_state, planning_scene, move_group);
    const auto strategy_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - strategy_start_time).count();
    RCLCPP_INFO(
      get_logger(),
      "Weld strategy search finished in %.3fs: %s",
      strategy_seconds,
      plan_result.report.toString().c_str());
    publishDisplayTrajectory(plan_result.start_state, plan_result.trajectories);

    const std::size_t completed_segments = plan_result.report.success ?
      total_segments - std::min(total_segments, plan_result.report.segmented_breakpoints.size()) :
      std::min(total_segments, plan_result.report.failed_segment);
    publishMarkers(
      points,
      display_poses,
      completed_segments,
      plan_result.report.success ? kNoActiveSegment : plan_result.report.failed_segment,
      !plan_result.report.success,
      plan_result.report.segmented_breakpoints);

    if (!plan_result.report.success) {
      publish_feedback("failed", completed_segments, 1.0F);
      finish(
        goal_handle,
        result,
        false,
        completed_segments,
        total_segments,
        plan_result.report.strategy,
        plan_result.report.toString());
      return;
    }

    if (!goal->execute) {
      publish_feedback("planned", total_segments, 1.0F);
      finish(goal_handle, result, true, completed_segments, total_segments, "", plan_result.report.toString());
      return;
    }

    for (std::size_t index = 0; index < plan_result.trajectories.size(); ++index) {
      if (goal_handle->is_canceling()) {
        move_group->stop();
        finish(goal_handle, result, false, completed_segments, total_segments, "canceled", "Goal canceled.");
        return;
      }

      publish_feedback("executing", std::min(index, total_segments), 0.75F);
      const auto execute_result = move_group->execute(plan_result.trajectories[index]);
      if (execute_result != moveit::core::MoveItErrorCode::SUCCESS) {
        finish(goal_handle, result, false, completed_segments, total_segments, "execution", "Execution failed.");
        return;
      }
    }

    publish_feedback("completed", total_segments, 1.0F);
    finish(goal_handle, result, true, completed_segments, total_segments, "", plan_result.report.toString());
  }

  void finish(const std::shared_ptr<GoalHandle>& goal_handle,
              const std::shared_ptr<ExecuteHybridWeldTask::Result>& result,
              bool success,
              std::size_t completed_segments,
              std::size_t total_segments,
              const std::string& failed_stage,
              const std::string& message) const
  {
    result->success = success;
    result->completed_segments = static_cast<uint32_t>(completed_segments);
    result->total_segments = static_cast<uint32_t>(total_segments);
    result->best_cost = 0.0;
    result->failed_stage = failed_stage;
    result->message = message;
    if (success) {
      goal_handle->succeed(result);
    } else if (goal_handle->is_canceling()) {
      goal_handle->canceled(result);
    } else {
      goal_handle->abort(result);
    }
  }

  std::vector<geometry_msgs::msg::Point>
  transformTaskPoints(const ExecuteHybridWeldTask::Goal& goal,
                      std::vector<geometry_msgs::msg::Pose>& display_poses) const
  {
    std::vector<geometry_msgs::msg::Point> points;
    points.reserve(goal.task.points.size());

    const std::string source_frame =
      goal.task.header.frame_id.empty() ? config_.base_frame : goal.task.header.frame_id;

    for (const auto& task_point : goal.task.points) {
      geometry_msgs::msg::PoseStamped source;
      source.header = goal.task.header;
      source.header.frame_id = source_frame;
      source.header.stamp = rclcpp::Time(0);
      source.pose = task_point.pose;

      geometry_msgs::msg::PoseStamped transformed;
      if (source_frame == config_.base_frame) {
        transformed = source;
      } else {
        transformed = tf_buffer_.transform(source, config_.base_frame, tf2::durationFromSec(tf_timeout_seconds_));
      }

      if (!points.empty()) {
        const auto& previous = points.back();
        const double dx = previous.x - transformed.pose.position.x;
        const double dy = previous.y - transformed.pose.position.y;
        const double dz = previous.z - transformed.pose.position.z;
        if (std::sqrt(dx * dx + dy * dy + dz * dz) < 1e-5) {
          continue;
        }
      }
      points.push_back(transformed.pose.position);
    }

    display_poses = buildDisplayPoses(points);
    return points;
  }

  std::vector<geometry_msgs::msg::Pose>
  buildDisplayPoses(const std::vector<geometry_msgs::msg::Point>& points) const
  {
    std::vector<geometry_msgs::msg::Pose> poses;
    poses.reserve(points.size());
    if (points.size() < 2) {
      return poses;
    }

    proj::WeldPoseSampler sampler(config_);
    for (std::size_t index = 0; index < points.size(); ++index) {
      const std::size_t segment_index = index + 1 < points.size() ? index : index - 1;
      proj::WeldSample sample;
      sample.point = points[index];
      sample.segment_start = points[segment_index];
      sample.segment_end = points[segment_index + 1];
      sample.source_segment = segment_index;
      const auto candidates = sampler.generatePoseCandidates(sample);
      geometry_msgs::msg::Pose pose;
      pose.position = points[index];
      pose.orientation.w = 1.0;
      if (!candidates.empty()) {
        pose = candidates.front().pose;
      }
      poses.push_back(pose);
    }
    return poses;
  }

  void publishDisplayTrajectory(const moveit_msgs::msg::RobotState& start_state,
                                const std::vector<moveit_msgs::msg::RobotTrajectory>& trajectories) const
  {
    moveit_msgs::msg::DisplayTrajectory display;
    display.trajectory_start = start_state;
    display.trajectory = trajectories;
    display_trajectory_pub_->publish(display);
  }

  void publishMarkers(const std::vector<geometry_msgs::msg::Point>& points,
                      const std::vector<geometry_msgs::msg::Pose>& display_poses,
                      std::size_t completed_segments,
                      std::size_t active_segment,
                      bool failed,
                      const std::vector<std::size_t>& breakpoints) const
  {
    visualization_msgs::msg::MarkerArray marker_array;
    visualization_msgs::msg::Marker clear_marker;
    clear_marker.header.frame_id = config_.base_frame;
    clear_marker.header.stamp = now();
    clear_marker.ns = "weld_strategy";
    clear_marker.id = 0;
    clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
    marker_array.markers.push_back(clear_marker);

    visualization_msgs::msg::Marker line_strip;
    line_strip.header = clear_marker.header;
    line_strip.ns = "weld_strategy";
    line_strip.id = 1;
    line_strip.type = visualization_msgs::msg::Marker::LINE_STRIP;
    line_strip.action = visualization_msgs::msg::Marker::ADD;
    line_strip.scale.x = 0.01;
    line_strip.color = color(0.1F, 0.85F, 0.65F, 1.0F);
    line_strip.points = points;
    marker_array.markers.push_back(line_strip);

    for (std::size_t index = 0; index < points.size(); ++index) {
      const bool breakpoint =
        std::find(breakpoints.begin(), breakpoints.end(), index) != breakpoints.end() ||
        (index > 0 && std::find(breakpoints.begin(), breakpoints.end(), index - 1) != breakpoints.end());
      const bool active = active_segment != kNoActiveSegment && (index == active_segment || index == active_segment + 1);
      const bool completed = index <= completed_segments;

      visualization_msgs::msg::Marker sphere;
      sphere.header = clear_marker.header;
      sphere.ns = "weld_strategy_points";
      sphere.id = static_cast<int>(10 + index);
      sphere.type = visualization_msgs::msg::Marker::SPHERE;
      sphere.action = visualization_msgs::msg::Marker::ADD;
      sphere.pose.position = points[index];
      sphere.pose.orientation.w = 1.0;
      sphere.scale.x = 0.035;
      sphere.scale.y = 0.035;
      sphere.scale.z = 0.035;
      if (failed && active) {
        sphere.color = color(0.95F, 0.05F, 0.05F, 0.95F);
      } else if (breakpoint) {
        sphere.color = color(0.95F, 0.15F, 0.05F, 0.95F);
      } else if (active) {
        sphere.color = color(1.0F, 0.78F, 0.05F, 0.95F);
      } else if (completed) {
        sphere.color = color(0.05F, 0.65F, 0.25F, 0.95F);
      } else {
        sphere.color = color(0.9F, 0.35F, 0.1F, 0.9F);
      }
      marker_array.markers.push_back(sphere);

      if (index < display_poses.size()) {
        const std::array<std::tuple<const char*, geometry_msgs::msg::Quaternion, std_msgs::msg::ColorRGBA>, 3> axes{
          std::make_tuple(
            "weld_strategy_x_axis",
            display_poses[index].orientation,
            color(0.95F, 0.1F, 0.08F, 0.95F)),
          std::make_tuple(
            "weld_strategy_y_axis",
            orientationWithLocalOffset(display_poses[index].orientation, 0.0, 0.0, 1.57079632679),
            color(0.05F, 0.75F, 0.2F, 0.95F)),
          std::make_tuple(
            "weld_strategy_z_axis",
            orientationWithLocalOffset(display_poses[index].orientation, 0.0, -1.57079632679, 0.0),
            color(0.15F, 0.35F, 1.0F, 0.95F)),
        };

        for (std::size_t axis_index = 0; axis_index < axes.size(); ++axis_index) {
          visualization_msgs::msg::Marker arrow;
          arrow.header = clear_marker.header;
          arrow.ns = std::get<0>(axes[axis_index]);
          arrow.id = static_cast<int>(1000 + index * 3 + axis_index);
          arrow.type = visualization_msgs::msg::Marker::ARROW;
          arrow.action = visualization_msgs::msg::Marker::ADD;
          arrow.pose = display_poses[index];
          arrow.pose.orientation = std::get<1>(axes[axis_index]);
          arrow.scale.x = axis_index == 0 ? 0.13 : 0.095;
          arrow.scale.y = 0.008;
          arrow.scale.z = 0.018;
          arrow.color = std::get<2>(axes[axis_index]);
          marker_array.markers.push_back(arrow);
        }
      }
    }

    marker_pub_->publish(marker_array);
  }

  proj::WeldPlannerConfig config_;
  std::string robot_description_param_;
  std::string action_name_;
  std::string output_trajectory_topic_;
  std::string output_marker_topic_;
  double tf_timeout_seconds_{ 0.25 };

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  planning_scene_monitor::PlanningSceneMonitorPtr planning_scene_monitor_;
  rclcpp::TimerBase::SharedPtr init_timer_;
  rclcpp_action::Server<ExecuteHybridWeldTask>::SharedPtr action_server_;
  rclcpp::Publisher<moveit_msgs::msg::DisplayTrajectory>::SharedPtr display_trajectory_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;

  std::atomic_bool busy_{ false };
  mutable std::mutex active_move_group_mutex_;
  std::mutex execution_mutex_;
  std::shared_ptr<mgi::MoveGroupInterface> active_move_group_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<WeldStrategyPlannerNode>(rclcpp::NodeOptions()));
  rclcpp::shutdown();
  return 0;
}
