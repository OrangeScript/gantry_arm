#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Vector3.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker_array.hpp>

#if __has_include(<moveit/planning_scene_monitor/planning_scene_monitor.hpp>)
#include <moveit/planning_scene_monitor/planning_scene_monitor.hpp>
#else
#include <moveit/planning_scene_monitor/planning_scene_monitor.h>
#endif

#if __has_include(<tf2_geometry_msgs/tf2_geometry_msgs.hpp>)
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#else
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#endif

namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kTinyValue = 1e-9;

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

tf2::Vector3 normalizeOrThrow(const std::vector<double>& values, const tf2::Vector3& fallback)
{
  if (values.size() != 3) {
    return fallback;
  }

  tf2::Vector3 axis(values[0], values[1], values[2]);
  if (axis.length2() < kTinyValue) {
    return fallback;
  }

  return axis.normalized();
}

std::vector<double> buildWrappedSamples(int count)
{
  std::vector<double> samples;
  samples.reserve(static_cast<std::size_t>(std::max(1, count)));

  if (count <= 1) {
    samples.push_back(0.0);
    return samples;
  }

  samples.push_back(0.0);
  for (int step_index = 1; static_cast<int>(samples.size()) < count; ++step_index) {
    const double step = 2.0 * kPi * static_cast<double>(step_index) / static_cast<double>(count);
    samples.push_back(step);

    const bool is_half_turn = (count % 2 == 0) && (step_index == count / 2);
    if (!is_half_turn && static_cast<int>(samples.size()) < count) {
      samples.push_back(-step);
    }
  }

  return samples;
}

std::vector<double> buildRangeSamples(int count, double min_value, double max_value)
{
  std::vector<double> samples;
  samples.reserve(static_cast<std::size_t>(std::max(1, count)));

  if (count <= 1) {
    samples.push_back(0.5 * (min_value + max_value));
    return samples;
  }

  for (int index = 0; index < count; ++index) {
    const double ratio = static_cast<double>(index) / static_cast<double>(count - 1);
    samples.push_back(min_value + (max_value - min_value) * ratio);
  }

  std::stable_sort(samples.begin(), samples.end(), [](double lhs, double rhs) {
    const double lhs_abs = std::abs(lhs);
    const double rhs_abs = std::abs(rhs);
    if (std::abs(lhs_abs - rhs_abs) < kTinyValue) {
      return lhs > rhs;
    }
    return lhs_abs < rhs_abs;
  });

  return samples;
}

tf2::Quaternion shortestArcQuaternion(const tf2::Vector3& from, const tf2::Vector3& to)
{
  tf2::Vector3 from_normalized = from.normalized();
  tf2::Vector3 to_normalized = to.normalized();
  const double dot = std::clamp(from_normalized.dot(to_normalized), -1.0, 1.0);

  if (dot > 1.0 - 1e-6) {
    tf2::Quaternion identity;
    identity.setRPY(0.0, 0.0, 0.0);
    return identity;
  }

  if (dot < -1.0 + 1e-6) {
    tf2::Vector3 orthogonal = from_normalized.cross(tf2::Vector3(1.0, 0.0, 0.0));
    if (orthogonal.length2() < kTinyValue) {
      orthogonal = from_normalized.cross(tf2::Vector3(0.0, 1.0, 0.0));
    }
    orthogonal.normalize();
    tf2::Quaternion quaternion(orthogonal, kPi);
    quaternion.normalize();
    return quaternion;
  }

  tf2::Vector3 axis = from_normalized.cross(to_normalized);
  tf2::Quaternion quaternion(axis.x(), axis.y(), axis.z(), 1.0 + dot);
  quaternion.normalize();
  return quaternion;
}
}  // namespace

class OrientationSpaceSamplerNode : public rclcpp::Node
{
public:
  explicit OrientationSpaceSamplerNode(const rclcpp::NodeOptions& options)
  : Node("orientation_space_sampler_node", options)
  , tf_buffer_(get_clock())
  , static_tf_broadcaster_(std::make_unique<tf2_ros::StaticTransformBroadcaster>(this))
  , tf_listener_(tf_buffer_)
  {
    planning_group_ = getOrDeclareParameter<std::string>("planning_group", "whole");
    end_effector_link_ = getOrDeclareParameter<std::string>("end_effector_link", "eef");
    robot_description_param_ = getOrDeclareParameter<std::string>("robot_description_param", "robot_description");
    pose_reference_frame_ = getOrDeclareParameter<std::string>("pose_reference_frame", "world");
    input_topic_ = getOrDeclareParameter<std::string>("input_topic", "/clicked_point");
    output_pose_topic_ = getOrDeclareParameter<std::string>("output_pose_topic", "/collision_free_pose_samples");
    best_pose_topic_ = getOrDeclareParameter<std::string>("best_pose_topic", "/best_collision_free_pose");
    output_marker_topic_ = getOrDeclareParameter<std::string>("output_marker_topic", "/collision_free_pose_markers");
    static_tf_child_frame_ = getOrDeclareParameter<std::string>("static_tf_child_frame", "best_collision_free_pose");
    num_azimuth_samples_ = getOrDeclareParameter<int>("num_azimuth_samples", 24);
    num_elevation_samples_ = getOrDeclareParameter<int>("num_elevation_samples", 9);
    num_roll_samples_ = getOrDeclareParameter<int>("num_roll_samples", 12);
    min_elevation_degrees_ = getOrDeclareParameter<double>("min_elevation_degrees", -80.0);
    max_elevation_degrees_ = getOrDeclareParameter<double>("max_elevation_degrees", 80.0);
    ik_timeout_seconds_ = getOrDeclareParameter<double>("ik_timeout_seconds", 0.05);
    marker_length_ = getOrDeclareParameter<double>("marker_length", 0.18);
    marker_radius_ = getOrDeclareParameter<double>("marker_radius", 0.012);
    joint_distance_weight_ = getOrDeclareParameter<double>("joint_distance_weight", 1.0);
    orientation_distance_weight_ = getOrDeclareParameter<double>("orientation_distance_weight", 0.35);
    tool_forward_axis_ = getOrDeclareParameter<std::vector<double>>(
      "tool_forward_axis", std::vector<double>{1.0, 0.0, 0.0});
    tool_rpy_offset_ = getOrDeclareParameter<std::vector<double>>(
      "tool_rpy_offset", std::vector<double>{0.0, 0.0, 0.0});

    if (tool_rpy_offset_.size() == 3) {
      tool_offset_.setRPY(tool_rpy_offset_[0], tool_rpy_offset_[1], tool_rpy_offset_[2]);
      tool_offset_.normalize();
    } else {
      tool_offset_.setRPY(0.0, 0.0, 0.0);
    }

    pose_pub_ = create_publisher<geometry_msgs::msg::PoseArray>(output_pose_topic_, 10);
    best_pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>(best_pose_topic_, 10);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(output_marker_topic_, 10);
    clicked_point_sub_ = create_subscription<geometry_msgs::msg::PointStamped>(
      input_topic_,
      10,
      std::bind(&OrientationSpaceSamplerNode::clickedPointCallback, this, std::placeholders::_1));

    init_timer_ = create_wall_timer(
      std::chrono::milliseconds(250), std::bind(&OrientationSpaceSamplerNode::initializeMoveIt, this));

    RCLCPP_INFO(
      get_logger(),
      "姿态采样节点已启动：监听 %s，规划组=%s，末端链路=%s，输出姿态=%s。",
      input_topic_.c_str(),
      planning_group_.c_str(),
      end_effector_link_.c_str(),
      best_pose_topic_.c_str());
  }

private:
  struct CandidateSolution
  {
    geometry_msgs::msg::Pose pose;
    moveit::core::RobotState state;
    double score{ 0.0 };

    explicit CandidateSolution(const moveit::core::RobotState& robot_state)
    : state(robot_state)
    {
    }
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
      node, robot_description_param_, "orientation_space_sampler_scene");

    if (!planning_scene_monitor_->getPlanningScene()) {
      planning_scene_monitor_.reset();
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 3000, "等待 MoveIt 机器人模型和规划场景参数就绪...");
      return;
    }

    planning_scene_monitor_->startSceneMonitor();
    planning_scene_monitor_->startWorldGeometryMonitor();
    planning_scene_monitor_->startStateMonitor();

    init_timer_->cancel();
    RCLCPP_INFO(get_logger(), "PlanningSceneMonitor 已就绪，开始响应 clicked point。");
  }

  void clickedPointCallback(const geometry_msgs::msg::PointStamped::SharedPtr message)
  {
    if (!planning_scene_monitor_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "PlanningSceneMonitor 尚未就绪，忽略本次点位。");
      return;
    }

    geometry_msgs::msg::PointStamped point_in_reference_frame;
    try {
      point_in_reference_frame = transformPoint(*message);
    } catch (const tf2::TransformException& exception) {
      RCLCPP_WARN(
        get_logger(),
        "无法把点从 %s 变换到 %s：%s",
        message->header.frame_id.c_str(),
        pose_reference_frame_.c_str(),
        exception.what());
      return;
    }

    const auto best_solution = selectBestCollisionFreePose(point_in_reference_frame.point);

    geometry_msgs::msg::PoseArray pose_array;
    pose_array.header = point_in_reference_frame.header;
    pose_array.header.stamp = now();

    if (!best_solution) {
      pose_pub_->publish(pose_array);
      marker_pub_->publish(buildMarkerArray(pose_array));
      RCLCPP_WARN(
        get_logger(),
        "点 [%.3f, %.3f, %.3f] 未找到无碰撞最优姿态。",
        point_in_reference_frame.point.x,
        point_in_reference_frame.point.y,
        point_in_reference_frame.point.z);
      return;
    }

    pose_array.poses.push_back(best_solution->pose);
    pose_pub_->publish(pose_array);

    geometry_msgs::msg::PoseStamped best_pose;
    best_pose.header = pose_array.header;
    best_pose.pose = best_solution->pose;
    best_pose_pub_->publish(best_pose);

    marker_pub_->publish(buildMarkerArray(pose_array));
    publishStaticTransform(best_pose);

    RCLCPP_INFO(
      get_logger(),
      "点 [%.3f, %.3f, %.3f] 采样完成：输出 1 个最优无碰撞姿态，score=%.4f，静态TF=%s。",
      point_in_reference_frame.point.x,
      point_in_reference_frame.point.y,
      point_in_reference_frame.point.z,
      best_solution->score,
      static_tf_child_frame_.c_str());
  }

  geometry_msgs::msg::PointStamped transformPoint(const geometry_msgs::msg::PointStamped& message)
  {
    if (message.header.frame_id.empty() || message.header.frame_id == pose_reference_frame_) {
      geometry_msgs::msg::PointStamped transformed = message;
      transformed.header.frame_id = pose_reference_frame_;
      return transformed;
    }

    return tf_buffer_.transform(message, pose_reference_frame_, tf2::durationFromSec(0.2));
  }

  std::vector<geometry_msgs::msg::Pose> generateCandidatePoses(const geometry_msgs::msg::Point& point) const
  {
    std::vector<geometry_msgs::msg::Pose> poses;
    const auto azimuth_samples = buildWrappedSamples(num_azimuth_samples_);
    const auto elevation_samples = buildRangeSamples(
      num_elevation_samples_, min_elevation_degrees_ * kPi / 180.0, max_elevation_degrees_ * kPi / 180.0);
    const auto roll_samples = buildWrappedSamples(num_roll_samples_);
    const tf2::Vector3 tool_axis = normalizeOrThrow(tool_forward_axis_, tf2::Vector3(1.0, 0.0, 0.0));

    poses.reserve(
      static_cast<std::size_t>(std::max(1, num_azimuth_samples_ * num_elevation_samples_ * num_roll_samples_)));

    for (double elevation : elevation_samples) {
      const double cos_elevation = std::cos(elevation);
      for (double azimuth : azimuth_samples) {
        tf2::Vector3 target_direction(
          cos_elevation * std::cos(azimuth),
          cos_elevation * std::sin(azimuth),
          std::sin(elevation));
        target_direction.normalize();

        const tf2::Quaternion align_quaternion = shortestArcQuaternion(tool_axis, target_direction);

        for (double roll : roll_samples) {
          tf2::Quaternion roll_quaternion(target_direction, roll);
          tf2::Quaternion orientation = roll_quaternion * align_quaternion * tool_offset_;
          orientation.normalize();

          geometry_msgs::msg::Pose pose;
          pose.position = point;
          pose.orientation = toQuaternionMsg(orientation);
          poses.push_back(pose);
        }
      }
    }

    return poses;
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

  double jointDistanceScore(const moveit::core::RobotState& seed_state,
                            const moveit::core::RobotState& candidate_state,
                            const moveit::core::JointModelGroup* joint_model_group) const
  {
    std::vector<double> seed_values;
    std::vector<double> candidate_values;
    seed_state.copyJointGroupPositions(joint_model_group, seed_values);
    candidate_state.copyJointGroupPositions(joint_model_group, candidate_values);

    double distance = 0.0;
    for (std::size_t index = 0; index < std::min(seed_values.size(), candidate_values.size()); ++index) {
      distance += std::abs(candidate_values[index] - seed_values[index]);
    }
    return distance;
  }

  std::optional<CandidateSolution> selectBestCollisionFreePose(const geometry_msgs::msg::Point& point)
  {
    std::optional<CandidateSolution> best_solution;

    planning_scene_monitor::LockedPlanningSceneRO scene(planning_scene_monitor_);
    if (!scene) {
      RCLCPP_WARN(get_logger(), "无法读取当前规划场景。");
      return best_solution;
    }

    const moveit::core::JointModelGroup* joint_model_group = scene->getRobotModel()->getJointModelGroup(planning_group_);
    if (joint_model_group == nullptr) {
      RCLCPP_ERROR(get_logger(), "规划组 %s 不存在。", planning_group_.c_str());
      return best_solution;
    }

    moveit::core::RobotState seed_state(scene->getCurrentState());
    seed_state.update();
    const geometry_msgs::msg::Pose current_pose = currentEndEffectorPose(seed_state);

    const auto candidate_poses = generateCandidatePoses(point);

    for (const auto& pose : candidate_poses) {
      moveit::core::RobotState candidate_state(seed_state);
      const bool found_ik = candidate_state.setFromIK(joint_model_group, pose, end_effector_link_, ik_timeout_seconds_);
      if (!found_ik) {
        continue;
      }

      candidate_state.update();
      if (!candidate_state.satisfiesBounds(joint_model_group)) {
        continue;
      }

      if (scene->isStateColliding(candidate_state, planning_group_, false)) {
        continue;
      }

      CandidateSolution candidate(candidate_state);
      candidate.pose = pose;
      candidate.score = joint_distance_weight_ * jointDistanceScore(seed_state, candidate_state, joint_model_group) +
                        orientation_distance_weight_ * quaternionAngularDistance(current_pose.orientation, pose.orientation);

      if (!best_solution || candidate.score < best_solution->score) {
        best_solution = std::move(candidate);
      }
    }

    return best_solution;
  }

  void publishStaticTransform(const geometry_msgs::msg::PoseStamped& best_pose)
  {
    geometry_msgs::msg::TransformStamped transform;
    transform.header = best_pose.header;
    transform.child_frame_id = static_tf_child_frame_;
    transform.transform.translation.x = best_pose.pose.position.x;
    transform.transform.translation.y = best_pose.pose.position.y;
    transform.transform.translation.z = best_pose.pose.position.z;
    transform.transform.rotation = best_pose.pose.orientation;
    static_tf_broadcaster_->sendTransform(transform);
  }

  visualization_msgs::msg::MarkerArray buildMarkerArray(const geometry_msgs::msg::PoseArray& pose_array) const
  {
    visualization_msgs::msg::MarkerArray marker_array;

    visualization_msgs::msg::Marker clear_marker;
    clear_marker.header = pose_array.header;
    clear_marker.ns = "orientation_space";
    clear_marker.id = 0;
    clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
    marker_array.markers.push_back(clear_marker);

    for (std::size_t index = 0; index < pose_array.poses.size(); ++index) {
      visualization_msgs::msg::Marker marker;
      marker.header = pose_array.header;
      marker.ns = "orientation_space";
      marker.id = static_cast<int>(index + 1);
      marker.type = visualization_msgs::msg::Marker::ARROW;
      marker.action = visualization_msgs::msg::Marker::ADD;
      marker.pose = pose_array.poses[index];
      marker.scale.x = marker_length_;
      marker.scale.y = marker_radius_;
      marker.scale.z = marker_radius_ * 1.8;

      const double hue_ratio = pose_array.poses.empty() ? 0.0 : static_cast<double>(index) / pose_array.poses.size();
      marker.color.r = static_cast<float>(0.15 + 0.75 * (1.0 - hue_ratio));
      marker.color.g = static_cast<float>(0.35 + 0.45 * hue_ratio);
      marker.color.b = static_cast<float>(0.95 - 0.55 * hue_ratio);
      marker.color.a = 0.55f;
      marker.lifetime = rclcpp::Duration::from_seconds(0.0);
      marker_array.markers.push_back(marker);
    }

    return marker_array;
  }

  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr clicked_point_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr pose_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr best_pose_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::TimerBase::SharedPtr init_timer_;
  planning_scene_monitor::PlanningSceneMonitorPtr planning_scene_monitor_;
  tf2_ros::Buffer tf_buffer_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;
  tf2_ros::TransformListener tf_listener_;

  std::string planning_group_;
  std::string end_effector_link_;
  std::string robot_description_param_;
  std::string pose_reference_frame_;
  std::string input_topic_;
  std::string output_pose_topic_;
  std::string best_pose_topic_;
  std::string output_marker_topic_;
  std::string static_tf_child_frame_;
  int num_azimuth_samples_;
  int num_elevation_samples_;
  int num_roll_samples_;
  double min_elevation_degrees_;
  double max_elevation_degrees_;
  double ik_timeout_seconds_;
  double marker_length_;
  double marker_radius_;
  double joint_distance_weight_;
  double orientation_distance_weight_;
  std::vector<double> tool_forward_axis_;
  std::vector<double> tool_rpy_offset_;
  tf2::Quaternion tool_offset_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);

  try {
    auto node = std::make_shared<OrientationSpaceSamplerNode>(rclcpp::NodeOptions());
    rclcpp::spin(node);
  } catch (const std::exception& exception) {
    RCLCPP_FATAL(rclcpp::get_logger("orientation_space_sampler_node"), "节点启动失败：%s", exception.what());
    rclcpp::shutdown();
    return 1;
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("orientation_space_sampler_node"), "节点启动失败：未知异常");
    rclcpp::shutdown();
    return 1;
  }

  rclcpp::shutdown();
  return 0;
}