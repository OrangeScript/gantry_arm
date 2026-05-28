#include <algorithm>
#include <atomic>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <moveit/task_constructor/container.h>
#include <moveit/task_constructor/solvers/cartesian_path.h>
#include <moveit/task_constructor/solvers/pipeline_planner.h>
#include <moveit/task_constructor/stages/current_state.h>
#include <moveit/task_constructor/stages/move_to.h>
#include <moveit/task_constructor/task.h>
#include <proj_interfaces/msg/optimized_waypoint_task.hpp>
#include <proj_interfaces/msg/waypoint_candidates.hpp>
#include <rclcpp/rclcpp.hpp>

namespace mtc = moveit::task_constructor;

class MtcLinearWaypointNode : public rclcpp::Node
{
public:
  using Task = mtc::Task;

  explicit MtcLinearWaypointNode(const rclcpp::NodeOptions& options)
  : Node("mtc_linear_waypoint_node", options)
  {
    planning_group_ = getOrDeclareParameter<std::string>("planning_group", "whole");
    end_effector_link_ = getOrDeclareParameter<std::string>("end_effector_link", "eef");
    optimized_topic_ = getOrDeclareParameter<std::string>("optimized_topic", "/task_waypoints_optimized");
    pose_reference_frame_ = getOrDeclareParameter<std::string>("pose_reference_frame", "world");

    max_solutions_ = getOrDeclareParameter<int>("max_solutions", 64);
    stage_timeout_seconds_ = getOrDeclareParameter<double>("stage_timeout_seconds", 10.0);
    relocation_interval_ = getOrDeclareParameter<int>("relocation_interval", 0);
    relocation_named_target_ = getOrDeclareParameter<std::string>("relocation_named_target", "ready");

    cartesian_step_ = getOrDeclareParameter<double>("cartesian_step", 0.005);
    cartesian_min_fraction_ = getOrDeclareParameter<double>("cartesian_min_fraction", 0.98);
    max_velocity_scale_ = getOrDeclareParameter<double>("max_velocity_scale", 0.1);
    max_acceleration_scale_ = getOrDeclareParameter<double>("max_acceleration_scale", 0.1);
    auto_execute_ = getOrDeclareParameter<bool>("auto_execute", false);

    waypoint_sub_ = create_subscription<proj_interfaces::msg::OptimizedWaypointTask>(
      optimized_topic_,
      10,
      std::bind(&MtcLinearWaypointNode::waypointsCallback, this, std::placeholders::_1));

    RCLCPP_INFO(get_logger(),
                "MTC node ready: optimized_topic=%s, group=%s, eef=%s, relocation_interval=%d, relocation_target=%s",
                optimized_topic_.c_str(),
                planning_group_.c_str(),
                end_effector_link_.c_str(),
                relocation_interval_,
                relocation_named_target_.c_str());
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
      std::shared_ptr<rclcpp::Node>(const_cast<MtcLinearWaypointNode*>(this), [](rclcpp::Node*) {}));
    planner->setMaxVelocityScalingFactor(max_velocity_scale_);
    planner->setMaxAccelerationScalingFactor(max_acceleration_scale_);
    return planner;
  }

  std::unique_ptr<mtc::stages::MoveTo> createRelocationStage(
    std::size_t point_index,
    const std::shared_ptr<mtc::solvers::PipelinePlanner>& free_planner) const
  {
    auto move_stage = std::make_unique<mtc::stages::MoveTo>(
      "relocate_before_point_" + std::to_string(point_index), free_planner);

    move_stage->setGroup(planning_group_);
    move_stage->setGoal(relocation_named_target_);
    move_stage->setTimeout(stage_timeout_seconds_);
    move_stage->properties().set("marker_ns", "mtc_waypoint_relocation");
    return move_stage;
  }

  bool shouldInsertRelocationBeforePoint(std::size_t point_index) const
  {
    return relocation_interval_ > 0 && point_index > 0 &&
           point_index % static_cast<std::size_t>(relocation_interval_) == 0;
  }

  std::unique_ptr<mtc::Alternatives> createPointAlternativesStage(
    std::size_t point_index,
    const proj_interfaces::msg::WaypointCandidates& waypoint,
    const std::string& frame_id,
    const std::shared_ptr<mtc::solvers::CartesianPath>& cartesian_planner,
    const std::shared_ptr<mtc::solvers::PipelinePlanner>& free_planner,
    bool use_free_planner) const
  {
    auto alternatives = std::make_unique<mtc::Alternatives>(
      "point_" + std::to_string(point_index) + "_alternatives");

    const std::string stage_prefix = use_free_planner ? "free_to_point_" : "linear_to_point_";

    for (std::size_t candidate_index = 0; candidate_index < waypoint.candidates.size(); ++candidate_index) {
      geometry_msgs::msg::PoseStamped target_pose;
      target_pose.header.frame_id = frame_id;
      target_pose.pose.position = waypoint.position;
      target_pose.pose.orientation = waypoint.candidates[candidate_index].orientation;

      std::shared_ptr<mtc::solvers::PlannerInterface> chosen_planner =
        use_free_planner
          ? std::static_pointer_cast<mtc::solvers::PlannerInterface>(free_planner)
          : std::static_pointer_cast<mtc::solvers::PlannerInterface>(cartesian_planner);

      auto move_stage = std::make_unique<mtc::stages::MoveTo>(
        stage_prefix + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index),
        chosen_planner);

      move_stage->setGroup(planning_group_);
      move_stage->setIKFrame(end_effector_link_);
      move_stage->setGoal(target_pose);
      move_stage->setTimeout(stage_timeout_seconds_);
      move_stage->properties().set("marker_ns", "mtc_waypoint_path");

      alternatives->add(std::move(move_stage));
    }

    return alternatives;
  }

  Task createTask(const std::vector<proj_interfaces::msg::WaypointCandidates>& waypoints,
                  const std::string& frame_id) const
  {
    Task task;
    task.setName("linear waypoint mtc task");
    task.loadRobotModel(std::shared_ptr<rclcpp::Node>(const_cast<MtcLinearWaypointNode*>(this), [](rclcpp::Node*) {}));

    task.setProperty("group", planning_group_);
    task.setProperty("ik_frame", end_effector_link_);
    task.enableIntrospection(true);

    auto current_state = std::make_unique<mtc::stages::CurrentState>("current_state");
    task.add(std::move(current_state));

    const auto cartesian_planner = createCartesianPlanner();
    const auto free_planner = createFreePlanner();

    for (std::size_t point_index = 0; point_index < waypoints.size(); ++point_index) {
      const bool insert_relocation = shouldInsertRelocationBeforePoint(point_index);
      if (insert_relocation) {
        task.add(createRelocationStage(point_index, free_planner));
      }

      const bool use_free = (point_index == 0) || insert_relocation;
      task.add(createPointAlternativesStage(point_index, waypoints[point_index], frame_id,
                                            cartesian_planner, free_planner, use_free));
    }

    return task;
  }

  void planTaskForWaypoints(proj_interfaces::msg::OptimizedWaypointTask message)
  {
    const auto reset_guard = std::shared_ptr<void>(nullptr, [this](void*) {
      task_running_.store(false);
    });

    if (message.waypoints.size() < 2) {
      RCLCPP_ERROR(get_logger(), "Need at least two optimized waypoints to build an MTC task.");
      return;
    }

    std::size_t candidate_count = 0;
    for (std::size_t point_index = 0; point_index < message.waypoints.size(); ++point_index) {
      candidate_count += message.waypoints[point_index].candidates.size();
      if (message.waypoints[point_index].candidates.empty()) {
        RCLCPP_ERROR(get_logger(), "Waypoint %zu in optimized input has no candidates.", point_index);
        return;
      }
    }

    const std::string frame_id = message.header.frame_id.empty() ? pose_reference_frame_ : message.header.frame_id;

    RCLCPP_INFO(get_logger(),
                "Building MTC task from optimized candidates: waypoints=%zu, candidates=%zu, frame=%s",
                message.waypoints.size(),
                candidate_count,
                frame_id.c_str());

    task_ = createTask(message.waypoints, frame_id);

    try {
      task_.init();
    } catch (mtc::InitStageException& exception) {
      RCLCPP_ERROR_STREAM(get_logger(), "MTC task initialization failed:\n" << exception);
      return;
    }

    const auto result = task_.plan(static_cast<std::size_t>(std::max(1, max_solutions_)));
    if (result != moveit::core::MoveItErrorCode::SUCCESS || task_.solutions().empty()) {
      std::ostringstream failure_stream;
      task_.explainFailure(failure_stream);
      RCLCPP_ERROR_STREAM(get_logger(), "MTC task planning failed:\n" << failure_stream.str());
      return;
    }

    task_.introspection().publishSolution(*task_.solutions().front());

    RCLCPP_INFO(get_logger(),
                "MTC task solved successfully: %zu solution(s) found and the best one was published.",
                task_.solutions().size());

    if (!auto_execute_) {
      return;
    }

    const auto execute_result = task_.execute(*task_.solutions().front());
    if (execute_result != moveit::core::MoveItErrorCode::SUCCESS) {
      RCLCPP_ERROR(get_logger(), "MTC task execution failed, MoveItErrorCode=%d.", execute_result.val);
      return;
    }

    RCLCPP_INFO(get_logger(), "MTC task execution finished.");
  }

  void waypointsCallback(const proj_interfaces::msg::OptimizedWaypointTask::SharedPtr message)
  {
    bool expected = false;
    if (!task_running_.compare_exchange_strong(expected, true)) {
      RCLCPP_WARN(get_logger(), "An MTC task is already running, ignoring the new optimized waypoint set.");
      return;
    }

    std::thread([this, message_copy = *message]() mutable {
      planTaskForWaypoints(std::move(message_copy));
    }).detach();
  }

  rclcpp::Subscription<proj_interfaces::msg::OptimizedWaypointTask>::SharedPtr waypoint_sub_;
  std::atomic_bool task_running_{ false };
  Task task_;

  std::string planning_group_;
  std::string end_effector_link_;
  std::string optimized_topic_;
  std::string pose_reference_frame_;

  int max_solutions_;
  double stage_timeout_seconds_;
  int relocation_interval_;
  std::string relocation_named_target_;
  double cartesian_step_;
  double cartesian_min_fraction_;
  double max_velocity_scale_;
  double max_acceleration_scale_;
  bool auto_execute_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);

  try {
    rclcpp::NodeOptions options;
    options.automatically_declare_parameters_from_overrides(true);

    auto node = std::make_shared<MtcLinearWaypointNode>(options);

    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();
  } catch (const std::exception& exception) {
    RCLCPP_FATAL(rclcpp::get_logger("mtc_linear_waypoint_node"), "Node startup failed: %s", exception.what());
    rclcpp::shutdown();
    return 1;
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("mtc_linear_waypoint_node"), "Node startup failed: unknown exception");
    rclcpp::shutdown();
    return 1;
  }

  rclcpp::shutdown();
  return 0;
}
