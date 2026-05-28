#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

#include <geometry_msgs/msg/pose_array.hpp>
#include <geometric_shapes/bodies.h>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit/planning_scene_monitor/current_state_monitor.hpp>
#include <moveit/planning_scene_monitor/planning_scene_monitor.hpp>
#include <moveit/robot_state/robot_state.hpp>
#include <proj/waypoint_orientation_utils.hpp>
#include <proj_interfaces/msg/optimized_waypoint_task.hpp>
#include <proj_interfaces/msg/orientation_candidate.hpp>
#include <proj_interfaces/msg/waypoint_candidates.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Vector3.hpp>

namespace pwo = proj::waypoint_orientation;

namespace
{
Eigen::Isometry3d toEigenPose(const geometry_msgs::msg::Point& point,
                              const geometry_msgs::msg::Quaternion& orientation)
{
  Eigen::Quaterniond quaternion(orientation.w, orientation.x, orientation.y, orientation.z);
  quaternion.normalize();

  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.linear() = quaternion.toRotationMatrix();
  pose.translation() = Eigen::Vector3d(point.x, point.y, point.z);
  return pose;
}
}  // namespace

class WaypointOrientationPrefilterNode : public rclcpp::Node
{
public:
  explicit WaypointOrientationPrefilterNode(const rclcpp::NodeOptions& options)
  : Node("waypoint_orientation_prefilter_node", options)
  {
    planning_group_ = getOrDeclareParameter<std::string>("planning_group", "whole");
    end_effector_link_ = getOrDeclareParameter<std::string>("end_effector_link", "eef");
    target_topic_ = getOrDeclareParameter<std::string>("target_topic", "/task_waypoints");
    optimized_topic_ = getOrDeclareParameter<std::string>("optimized_topic", "/task_waypoints_optimized");
    pose_reference_frame_ = getOrDeclareParameter<std::string>("pose_reference_frame", "world");

    num_roll_samples_ = getOrDeclareParameter<int>("num_roll_samples", 16);
    num_pitch_samples_ = getOrDeclareParameter<int>("num_pitch_samples", 3);
    pitch_range_degrees_ = getOrDeclareParameter<double>("pitch_range_degrees", 15.0);
    max_candidates_per_point_ = getOrDeclareParameter<int>("max_candidates_per_point", 6);

    orientation_reference_axis_ = getOrDeclareParameter<std::vector<double>>(
      "orientation_reference_axis", std::vector<double>{ 0.0, 0.0, -1.0 });
    tool_rpy_offset_ = getOrDeclareParameter<std::vector<double>>(
      "tool_rpy_offset", std::vector<double>{ 0.0, 0.0, 0.0 });
    clearance_axis_local_ = getOrDeclareParameter<std::vector<double>>(
      "clearance_axis_local", std::vector<double>{ 0.0, 0.0, 1.0 });

    current_state_wait_seconds_ = getOrDeclareParameter<double>("current_state_wait_seconds", 2.0);
    ik_timeout_seconds_ = getOrDeclareParameter<double>("ik_timeout_seconds", 0.05);
    ray_max_distance_ = getOrDeclareParameter<double>("ray_max_distance", 0.35);
    ray_origin_offset_ = getOrDeclareParameter<double>("ray_origin_offset", 0.01);
    ray_object_padding_ = getOrDeclareParameter<double>("ray_object_padding", 0.005);
    min_ray_clearance_ = getOrDeclareParameter<double>("min_ray_clearance", 0.03);
    require_bidirectional_ray_clearance_ =
      getOrDeclareParameter<bool>("require_bidirectional_ray_clearance", false);
    min_collision_clearance_ = getOrDeclareParameter<double>("min_collision_clearance", 0.005);

    if (tool_rpy_offset_.size() == 3) {
      tool_offset_.setRPY(tool_rpy_offset_[0], tool_rpy_offset_[1], tool_rpy_offset_[2]);
      tool_offset_.normalize();
    } else {
      tool_offset_.setRPY(0.0, 0.0, 0.0);
    }

    clearance_axis_vector_ = pwo::normalizedOrFallback(clearance_axis_local_, tf2::Vector3(0.0, 0.0, 1.0));

    optimized_pub_ = create_publisher<proj_interfaces::msg::OptimizedWaypointTask>(optimized_topic_, 10);
    waypoint_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
      target_topic_, 10,
      std::bind(&WaypointOrientationPrefilterNode::waypointsCallback, this, std::placeholders::_1));

    initializePlanningSceneMonitor();

    RCLCPP_INFO(get_logger(),
                "Waypoint prefilter ready: input=%s, output=%s, group=%s, eef=%s",
                target_topic_.c_str(),
                optimized_topic_.c_str(),
                planning_group_.c_str(),
                end_effector_link_.c_str());
  }

private:
  struct FilteredCandidate
  {
    geometry_msgs::msg::Quaternion orientation;
    double ray_clearance{ 0.0 };
    double collision_clearance{ 0.0 };

    double score() const
    {
      return std::min(ray_clearance, collision_clearance) + 0.05 * (ray_clearance + collision_clearance);
    }
  };

  struct PointFilterStats
  {
    std::size_t sampled{ 0 };
    std::size_t transform_failed{ 0 };
    std::size_t ray_failed{ 0 };
    std::size_t ik_failed{ 0 };
    std::size_t bounds_failed{ 0 };
    std::size_t collision_failed{ 0 };
    std::size_t collision_clearance_failed{ 0 };
    double best_ray_clearance{ 0.0 };
    double best_collision_clearance{ 0.0 };
  };

  template <typename T>
  T getOrDeclareParameter(const std::string& name, const T& default_value)
  {
    if (has_parameter(name)) {
      return get_parameter(name).get_value<T>();
    }
    return declare_parameter<T>(name, default_value);
  }

  void initializePlanningSceneMonitor()
  {
    auto self = std::shared_ptr<rclcpp::Node>(this, [](rclcpp::Node*) {});
    planning_scene_monitor_ =
      std::make_shared<planning_scene_monitor::PlanningSceneMonitor>(self, "robot_description");

    if (!planning_scene_monitor_ || !planning_scene_monitor_->getRobotModel()) {
      throw std::runtime_error("Failed to initialize PlanningSceneMonitor or robot model.");
    }

    joint_model_group_ = planning_scene_monitor_->getRobotModel()->getJointModelGroup(planning_group_);
    if (joint_model_group_ == nullptr) {
      throw std::runtime_error("Planning group '" + planning_group_ + "' was not found in the robot model.");
    }

    planning_scene_monitor_->startSceneMonitor();
    planning_scene_monitor_->startWorldGeometryMonitor();
    planning_scene_monitor_->startStateMonitor();
    planning_scene_monitor_->requestPlanningSceneState();
    planning_scene_monitor_->updateFrameTransforms();
    planning_scene_monitor_->updateSceneWithCurrentState();
  }

  std::optional<moveit::core::RobotState> fetchCurrentState() const
  {
    if (!planning_scene_monitor_) {
      return std::nullopt;
    }

    const auto& state_monitor = planning_scene_monitor_->getStateMonitor();
    if (!state_monitor) {
      RCLCPP_ERROR(get_logger(), "PlanningSceneMonitor has no CurrentStateMonitor.");
      return std::nullopt;
    }

    if (!state_monitor->waitForCompleteState(planning_group_, current_state_wait_seconds_)) {
      RCLCPP_ERROR(get_logger(),
                   "Timed out waiting for a complete robot state for group %s.",
                   planning_group_.c_str());
      return std::nullopt;
    }

    const auto [state_ptr, state_stamp] = state_monitor->getCurrentStateAndTime();
    (void)state_stamp;
    if (!state_ptr) {
      RCLCPP_ERROR(get_logger(), "CurrentStateMonitor returned a null RobotState.");
      return std::nullopt;
    }

    moveit::core::RobotState state_copy(*state_ptr);
    state_copy.update();
    return state_copy;
  }

  std::optional<Eigen::Isometry3d> transformTargetPose(const planning_scene::PlanningScene& scene,
                                                       const moveit::core::RobotState& state,
                                                       const std::string& frame_id,
                                                       const geometry_msgs::msg::Point& point,
                                                       const geometry_msgs::msg::Quaternion& orientation) const
  {
    const std::string resolved_frame = frame_id.empty() ? pose_reference_frame_ : frame_id;
    const Eigen::Isometry3d local_pose = toEigenPose(point, orientation);

    if (resolved_frame.empty() || resolved_frame == planning_scene_monitor_->getRobotModel()->getModelFrame()) {
      return local_pose;
    }

    if (!scene.knowsFrameTransform(state, resolved_frame)) {
      RCLCPP_ERROR(get_logger(), "Planning scene does not know transform for frame %s.", resolved_frame.c_str());
      return std::nullopt;
    }

    return scene.getFrameTransform(state, resolved_frame) * local_pose;
  }

  void populateWorldBodies(const planning_scene::PlanningScene& scene, bodies::BodyVector& world_bodies) const
  {
    const auto& world = scene.getWorld();

    for (const auto& object_id : world->getObjectIds()) {
      const auto object = world->getObject(object_id);
      if (!object) {
        continue;
      }

      for (std::size_t shape_index = 0; shape_index < object->shapes_.size(); ++shape_index) {
        const auto& shape = object->shapes_[shape_index];
        if (!shape || shape->type == shapes::OCTREE) {
          continue;
        }

        try {
          world_bodies.addBody(shape.get(), object->global_shape_poses_[shape_index], ray_object_padding_);
        } catch (const std::exception& exception) {
          RCLCPP_WARN(get_logger(),
                      "Skipping world shape %zu from object %s during ray prefilter: %s",
                      shape_index,
                      object_id.c_str(),
                      exception.what());
        }
      }
    }
  }

  double nearestIntersectionDistance(const bodies::BodyVector& world_bodies,
                                     const Eigen::Vector3d& origin,
                                     const Eigen::Vector3d& direction) const
  {
    double nearest = ray_max_distance_;
    bool found = false;

    for (std::size_t body_index = 0; body_index < world_bodies.getCount(); ++body_index) {
      const bodies::Body* body = world_bodies.getBody(static_cast<unsigned int>(body_index));
      if (!body) {
        continue;
      }

      if (body->containsPoint(origin)) {
        return 0.0;
      }

      EigenSTL::vector_Vector3d intersections;
      if (!body->intersectsRay(origin, direction, &intersections, 0)) {
        continue;
      }

      for (const auto& intersection : intersections) {
        const double distance = direction.dot(intersection - origin);
        if (distance > pwo::kTinyValue && distance < nearest) {
          nearest = distance;
          found = true;
        }
      }
    }

    return found ? nearest : ray_max_distance_;
  }

  double computeRayClearance(const bodies::BodyVector& world_bodies, const Eigen::Isometry3d& pose) const
  {
    Eigen::Vector3d direction = pose.linear() * Eigen::Vector3d(
      clearance_axis_vector_.x(), clearance_axis_vector_.y(), clearance_axis_vector_.z());
    if (direction.squaredNorm() < pwo::kTinyValue) {
      return 0.0;
    }
    direction.normalize();

    const Eigen::Vector3d point = pose.translation();
    const Eigen::Vector3d forward_origin = point + direction * ray_origin_offset_;
    const double forward = nearestIntersectionDistance(world_bodies, forward_origin, direction) + ray_origin_offset_;

    if (!require_bidirectional_ray_clearance_) {
      return forward;
    }

    const Eigen::Vector3d backward_origin = point - direction * ray_origin_offset_;
    const double backward = nearestIntersectionDistance(world_bodies, backward_origin, -direction) + ray_origin_offset_;
    return std::min(forward, backward);
  }

  std::optional<FilteredCandidate> evaluateCandidate(const planning_scene::PlanningScene& scene,
                                                     const moveit::core::RobotState& seed_state,
                                                     const bodies::BodyVector& world_bodies,
                                                     const std::string& frame_id,
                                                     const geometry_msgs::msg::Point& point,
                                                     const geometry_msgs::msg::Quaternion& orientation,
                                                     PointFilterStats& stats) const
  {
    ++stats.sampled;

    const auto transformed_pose = transformTargetPose(scene, seed_state, frame_id, point, orientation);
    if (!transformed_pose) {
      ++stats.transform_failed;
      return std::nullopt;
    }

    const double ray_clearance = computeRayClearance(world_bodies, *transformed_pose);
    stats.best_ray_clearance = std::max(stats.best_ray_clearance, ray_clearance);
    if (ray_clearance < min_ray_clearance_) {
      ++stats.ray_failed;
      return std::nullopt;
    }

    moveit::core::RobotState candidate_state(seed_state);
    if (!candidate_state.setFromIK(joint_model_group_, *transformed_pose, end_effector_link_, ik_timeout_seconds_)) {
      ++stats.ik_failed;
      return std::nullopt;
    }

    candidate_state.update();
    if (!candidate_state.satisfiesBounds(joint_model_group_)) {
      ++stats.bounds_failed;
      return std::nullopt;
    }

    if (scene.isStateColliding(candidate_state, planning_group_)) {
      ++stats.collision_failed;
      return std::nullopt;
    }

    const double collision_clearance = scene.distanceToCollision(candidate_state);
    stats.best_collision_clearance = std::max(stats.best_collision_clearance, collision_clearance);
    if (collision_clearance < min_collision_clearance_) {
      ++stats.collision_clearance_failed;
      return std::nullopt;
    }

    return FilteredCandidate{ orientation, ray_clearance, collision_clearance };
  }

  void processWaypoints(geometry_msgs::msg::PoseArray message)
  {
    const auto reset_guard = std::shared_ptr<void>(nullptr, [this](void*) {
      task_running_.store(false);
    });

    planning_scene_monitor_->updateFrameTransforms();
    planning_scene_monitor_->updateSceneWithCurrentState();

    const auto current_state = fetchCurrentState();
    if (!current_state) {
      return;
    }

    auto scene = planning_scene_monitor_->copyPlanningScene();
    if (!scene) {
      RCLCPP_ERROR(get_logger(), "Failed to copy the planning scene snapshot for waypoint filtering.");
      return;
    }

    const auto physical_points = pwo::collapsePhysicalPoints(message);
    if (physical_points.size() < 2) {
      RCLCPP_ERROR(get_logger(), "Need at least two distinct physical points before MTC preprocessing.");
      return;
    }

    const std::string frame_id = message.header.frame_id.empty() ? pose_reference_frame_ : message.header.frame_id;
    if (!frame_id.empty() && frame_id != planning_scene_monitor_->getRobotModel()->getModelFrame() &&
        !scene->knowsFrameTransform(*current_state, frame_id)) {
      RCLCPP_ERROR(get_logger(), "Cannot resolve waypoint frame %s in the planning scene.", frame_id.c_str());
      return;
    }

    bodies::BodyVector world_bodies;
    populateWorldBodies(*scene, world_bodies);

    proj_interfaces::msg::OptimizedWaypointTask optimized_message;
    optimized_message.header = message.header;
    optimized_message.header.frame_id = frame_id;
    optimized_message.waypoints.reserve(physical_points.size());

    std::size_t sampled_total = 0;
    std::size_t kept_total = 0;

    for (std::size_t point_index = 0; point_index < physical_points.size(); ++point_index) {
      const auto sampled_orientations = pwo::sampleOrientationCandidates(
        point_index,
        physical_points,
        orientation_reference_axis_,
        tool_offset_,
        num_roll_samples_,
        num_pitch_samples_,
        pitch_range_degrees_);

      sampled_total += sampled_orientations.size();

      std::vector<FilteredCandidate> filtered_candidates;
      filtered_candidates.reserve(sampled_orientations.size());
      PointFilterStats point_stats;

      for (const auto& orientation : sampled_orientations) {
        const auto filtered = evaluateCandidate(
          *scene, *current_state, world_bodies, frame_id, physical_points[point_index], orientation, point_stats);
        if (filtered) {
          filtered_candidates.push_back(*filtered);
        }
      }

      std::sort(filtered_candidates.begin(), filtered_candidates.end(), [](const FilteredCandidate& lhs,
                                                                          const FilteredCandidate& rhs) {
        if (std::abs(lhs.score() - rhs.score()) < pwo::kTinyValue) {
          return lhs.ray_clearance > rhs.ray_clearance;
        }
        return lhs.score() > rhs.score();
      });

      if (max_candidates_per_point_ > 0 &&
          static_cast<int>(filtered_candidates.size()) > max_candidates_per_point_) {
        filtered_candidates.resize(static_cast<std::size_t>(max_candidates_per_point_));
      }

      if (filtered_candidates.empty()) {
        RCLCPP_ERROR(get_logger(),
                     "Waypoint %zu has no collision-safe orientation candidates after prefiltering. sampled=%zu, "
                     "transform_failed=%zu, ray_failed=%zu, ik_failed=%zu, bounds_failed=%zu, collision_failed=%zu, "
                     "clearance_failed=%zu, best_ray=%.4f, best_collision=%.4f, min_ray=%.4f, min_collision=%.4f, "
                     "bidirectional_ray=%s",
                     point_index,
                     point_stats.sampled,
                     point_stats.transform_failed,
                     point_stats.ray_failed,
                     point_stats.ik_failed,
                     point_stats.bounds_failed,
                     point_stats.collision_failed,
                     point_stats.collision_clearance_failed,
                     point_stats.best_ray_clearance,
                     point_stats.best_collision_clearance,
                     min_ray_clearance_,
                     min_collision_clearance_,
                     require_bidirectional_ray_clearance_ ? "true" : "false");
        return;
      }

      kept_total += filtered_candidates.size();

      proj_interfaces::msg::WaypointCandidates waypoint_message;
      waypoint_message.position = physical_points[point_index];
      waypoint_message.candidates.reserve(filtered_candidates.size());
      for (const auto& candidate : filtered_candidates) {
        proj_interfaces::msg::OrientationCandidate candidate_message;
        candidate_message.orientation = candidate.orientation;
        candidate_message.ray_clearance = candidate.ray_clearance;
        candidate_message.collision_clearance = candidate.collision_clearance;
        waypoint_message.candidates.push_back(candidate_message);
      }

      optimized_message.waypoints.push_back(std::move(waypoint_message));
    }

    optimized_pub_->publish(optimized_message);

    RCLCPP_INFO(get_logger(),
                "Prefiltered %zu waypoints: sampled=%zu, kept=%zu, average_per_point=%.2f",
                optimized_message.waypoints.size(),
                sampled_total,
                kept_total,
                optimized_message.waypoints.empty()
                  ? 0.0
                  : static_cast<double>(kept_total) / static_cast<double>(optimized_message.waypoints.size()));
  }

  void waypointsCallback(const geometry_msgs::msg::PoseArray::SharedPtr message)
  {
    bool expected = false;
    if (!task_running_.compare_exchange_strong(expected, true)) {
      RCLCPP_WARN(get_logger(), "A waypoint prefilter task is already running; ignoring the new input.");
      return;
    }

    std::thread([this, message_copy = *message]() mutable {
      processWaypoints(std::move(message_copy));
    }).detach();
  }

  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr waypoint_sub_;
  rclcpp::Publisher<proj_interfaces::msg::OptimizedWaypointTask>::SharedPtr optimized_pub_;
  planning_scene_monitor::PlanningSceneMonitorPtr planning_scene_monitor_;
  const moveit::core::JointModelGroup* joint_model_group_{ nullptr };
  std::atomic_bool task_running_{ false };

  std::string planning_group_;
  std::string end_effector_link_;
  std::string target_topic_;
  std::string optimized_topic_;
  std::string pose_reference_frame_;

  int num_roll_samples_;
  int num_pitch_samples_;
  double pitch_range_degrees_;
  int max_candidates_per_point_;
  std::vector<double> orientation_reference_axis_;
  std::vector<double> tool_rpy_offset_;
  std::vector<double> clearance_axis_local_;
  double current_state_wait_seconds_;
  double ik_timeout_seconds_;
  double ray_max_distance_;
  double ray_origin_offset_;
  double ray_object_padding_;
  double min_ray_clearance_;
  bool require_bidirectional_ray_clearance_;
  double min_collision_clearance_;
  tf2::Quaternion tool_offset_;
  tf2::Vector3 clearance_axis_vector_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);

  try {
    rclcpp::NodeOptions options;
    options.automatically_declare_parameters_from_overrides(true);

    auto node = std::make_shared<WaypointOrientationPrefilterNode>(options);

    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();
  } catch (const std::exception& exception) {
    RCLCPP_FATAL(rclcpp::get_logger("waypoint_orientation_prefilter_node"),
                 "Node startup failed: %s",
                 exception.what());
    rclcpp::shutdown();
    return 1;
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("waypoint_orientation_prefilter_node"),
                 "Node startup failed: unknown exception");
    rclcpp::shutdown();
    return 1;
  }

  rclcpp::shutdown();
  return 0;
}