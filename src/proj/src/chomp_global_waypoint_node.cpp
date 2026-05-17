#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>

#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>
#include <moveit/common_planning_interface_objects/common_objects.hpp>
#include <moveit/planning_scene_monitor/current_state_monitor.hpp>
#include <moveit_msgs/msg/move_it_error_codes.hpp>
#include <moveit_msgs/msg/robot_trajectory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Vector3.hpp>

namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kTinyValue = 1e-6;
constexpr double kPosePositionTolerance = 1e-3;
constexpr double kPoseOrientationTolerance = 0.03;
constexpr double kDuplicatePointDistance = 1e-4;

// 将 tf2 四元数转成 ROS 消息，避免在姿态采样阶段反复写样板代码。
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

double pointDistance(const geometry_msgs::msg::Point& lhs, const geometry_msgs::msg::Point& rhs)
{
  const double dx = lhs.x - rhs.x;
  const double dy = lhs.y - rhs.y;
  const double dz = lhs.z - rhs.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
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
}  // namespace

class ChompGlobalWaypointNode : public rclcpp::Node
{
public:
  using Plan = moveit::planning_interface::MoveGroupInterface::Plan;

  explicit ChompGlobalWaypointNode(const rclcpp::NodeOptions& options)
  : Node("chomp_global_waypoint_node", options)
  {
    planning_group_ = getOrDeclareParameter<std::string>("planning_group", "whole");
    requested_end_effector_link_ = getOrDeclareParameter<std::string>("end_effector_link", "");
    planning_pipeline_id_ = getOrDeclareParameter<std::string>("planning_pipeline_id", "chomp");
    target_topic_ = getOrDeclareParameter<std::string>("target_topic", "/task_waypoints");
    pose_reference_frame_ = getOrDeclareParameter<std::string>("pose_reference_frame", "world");
    planning_time_ = getOrDeclareParameter<double>("planning_time", 12.0);
    num_planning_attempts_ = getOrDeclareParameter<int>("num_planning_attempts", 6);
    cartesian_step_ = getOrDeclareParameter<double>("cartesian_step", 0.005);
    interpolation_step_ = getOrDeclareParameter<double>("interpolation_step", 0.02);
    min_cartesian_fraction_ = getOrDeclareParameter<double>("min_cartesian_fraction", 0.98);
    num_roll_samples_ = getOrDeclareParameter<int>("num_roll_samples", 16);
    max_velocity_scale_ = getOrDeclareParameter<double>("max_velocity_scale", 0.15);
    max_acceleration_scale_ = getOrDeclareParameter<double>("max_acceleration_scale", 0.15);
    current_state_wait_seconds_ = getOrDeclareParameter<double>("current_state_wait_seconds", 2.0);
    max_state_age_seconds_ = getOrDeclareParameter<double>("max_state_age_seconds", 0.2);
    joint_state_heartbeat_age_seconds_ = getOrDeclareParameter<double>("joint_state_heartbeat_age_seconds", 0.5);
    max_segment_planning_seconds_ = getOrDeclareParameter<double>("max_segment_planning_seconds", 30.0);
    goal_position_tolerance_ = getOrDeclareParameter<double>("goal_position_tolerance", 0.001);
    goal_orientation_tolerance_ = getOrDeclareParameter<double>("goal_orientation_tolerance", 0.02);
    orientation_reference_axis_ = getOrDeclareParameter<std::vector<double>>(
      "orientation_reference_axis", std::vector<double>{0.0, 0.0, -1.0});
    tool_rpy_offset_ = getOrDeclareParameter<std::vector<double>>(
      "tool_rpy_offset", std::vector<double>{0.0, 0.0, 0.0});

    if (tool_rpy_offset_.size() == 3) {
      tool_offset_.setRPY(tool_rpy_offset_[0], tool_rpy_offset_[1], tool_rpy_offset_[2]);
      tool_offset_.normalize();
    } else {
      tool_offset_.setRPY(0.0, 0.0, 0.0);
    }

    waypoint_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
      target_topic_, 10,
      std::bind(&ChompGlobalWaypointNode::waypointsCallback, this, std::placeholders::_1));

    joint_state_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states",
      rclcpp::SensorDataQoS(),
      std::bind(&ChompGlobalWaypointNode::jointStateCallback, this, std::placeholders::_1));

    RCLCPP_INFO(get_logger(),
                "节点已启动，等待 MoveGroup 初始化，订阅话题: %s",
                target_topic_.c_str());
  }

  const std::string& planningGroup() const
  {
    return planning_group_;
  }

  void setMoveGroup(const std::shared_ptr<moveit::planning_interface::MoveGroupInterface>& move_group)
  {
    move_group_ = move_group;
    end_effector_link_ = resolveEndEffectorLink(requested_end_effector_link_);
    state_monitor_ = moveit::planning_interface::getSharedStateMonitor(
      std::shared_ptr<rclcpp::Node>(this, [](rclcpp::Node*) {}),
      move_group_->getRobotModel(),
      moveit::planning_interface::getSharedTF());
    state_monitor_->startStateMonitor();

    move_group_->setPlanningPipelineId(planning_pipeline_id_);
    move_group_->setPlanningTime(planning_time_);
    move_group_->setNumPlanningAttempts(std::max(1, num_planning_attempts_));
    move_group_->setMaxVelocityScalingFactor(std::clamp(max_velocity_scale_, 0.01, 1.0));
    move_group_->setMaxAccelerationScalingFactor(std::clamp(max_acceleration_scale_, 0.01, 1.0));
    move_group_->setGoalPositionTolerance(goal_position_tolerance_);
    move_group_->setGoalOrientationTolerance(goal_orientation_tolerance_);
    move_group_->setPoseReferenceFrame(pose_reference_frame_);
    move_group_->startStateMonitor();

    RCLCPP_INFO(get_logger(),
                "MoveGroup 已初始化: group=%s, pipeline=%s, planning_frame=%s, pose_reference_frame=%s, eef=%s",
                planning_group_.c_str(),
                planning_pipeline_id_.c_str(),
                move_group_->getPlanningFrame().c_str(),
                move_group_->getPoseReferenceFrame().c_str(),
                end_effector_link_.c_str());
  }

private:
  struct SegmentCandidate
  {
    geometry_msgs::msg::Quaternion orientation;
    std::optional<Plan> transition_plan;
    moveit_msgs::msg::RobotTrajectory linear_trajectory;
    double fraction{0.0};
    double score{std::numeric_limits<double>::infinity()};
  };

  template <typename T>
  T getOrDeclareParameter(const std::string& name, const T& default_value)
  {
    if (has_parameter(name)) {
      return get_parameter(name).get_value<T>();
    }
    return declare_parameter<T>(name, default_value);
  }

  std::string resolveEndEffectorLink(const std::string& requested_link)
  {
    const auto robot_model = move_group_->getRobotModel();
    const auto* joint_model_group = robot_model->getJointModelGroup(planning_group_);
    if (!joint_model_group) {
      throw std::runtime_error("规划组不存在: " + planning_group_);
    }

    if (!requested_link.empty() && joint_model_group->hasLinkModel(requested_link) &&
        move_group_->setEndEffectorLink(requested_link)) {
      return requested_link;
    }

    const auto configured_link = move_group_->getEndEffectorLink();
    if (!configured_link.empty() && joint_model_group->hasLinkModel(configured_link)) {
      return configured_link;
    }

    const auto& link_names = joint_model_group->getLinkModelNames();
    if (link_names.empty()) {
      throw std::runtime_error("规划组没有可用的末端 link: " + planning_group_);
    }

    move_group_->setEndEffectorLink(link_names.back());
    return link_names.back();
  }

// 将输入点列中的重复位置折叠掉，兼容上游可能发送“转向点 + 直线点”的情况。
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

  geometry_msgs::msg::Pose makePose(const geometry_msgs::msg::Point& position,
                                    const geometry_msgs::msg::Quaternion& orientation) const
  {
    geometry_msgs::msg::Pose pose;
    pose.position = position;
    pose.orientation = orientation;
    return pose;
  }

  // 从当前机器人状态读取 TCP 位姿，用于判断是否需要先做姿态/位姿过渡。
  geometry_msgs::msg::Pose poseFromState(const moveit::core::RobotState& state) const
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

  bool isSamePose(const geometry_msgs::msg::Pose& lhs, const geometry_msgs::msg::Pose& rhs) const
  {
    return pointDistance(lhs.position, rhs.position) <= kPosePositionTolerance &&
           quaternionAngularDistance(lhs.orientation, rhs.orientation) <= kPoseOrientationTolerance;
  }

  // 对轨迹做一个简单代价估计，用来在多个候选姿态里挑更平滑的解。
  double computeTrajectoryCost(const moveit_msgs::msg::RobotTrajectory& trajectory) const
  {
    const auto& points = trajectory.joint_trajectory.points;
    if (points.empty()) {
      return std::numeric_limits<double>::infinity();
    }

    double joint_motion = 0.0;
    for (std::size_t point_index = 1; point_index < points.size(); ++point_index) {
      const auto& previous = points[point_index - 1].positions;
      const auto& current = points[point_index].positions;
      const std::size_t joint_count = std::min(previous.size(), current.size());
      for (std::size_t joint_index = 0; joint_index < joint_count; ++joint_index) {
        joint_motion += std::abs(current[joint_index] - previous[joint_index]);
      }
    }

    const auto& duration = points.back().time_from_start;
    const double total_time = static_cast<double>(duration.sec) +
                              static_cast<double>(duration.nanosec) * 1e-9;
    return joint_motion + total_time;
  }

  // CHOMP/笛卡尔轨迹执行后，需要根据终点关节值推导下一段的起始状态。
  moveit::core::RobotState buildEndStateFromTrajectory(const moveit::core::RobotState& start_state,
                                                       const moveit_msgs::msg::RobotTrajectory& trajectory) const
  {
    moveit::core::RobotState final_state(start_state);
    const auto& joint_trajectory = trajectory.joint_trajectory;
    if (!joint_trajectory.points.empty() &&
        joint_trajectory.joint_names.size() == joint_trajectory.points.back().positions.size()) {
      final_state.setVariablePositions(joint_trajectory.joint_names, joint_trajectory.points.back().positions);
      final_state.update();
    }
    return final_state;
  }

  // 根据当前线段方向构造一个“朝向线段前进方向”的基础姿态。
  // 后面会在工具前进轴上继续做 roll 采样，寻找更合适的姿态。
  tf2::Quaternion buildBaseOrientation(const geometry_msgs::msg::Point& start,
                                       const geometry_msgs::msg::Point& end) const
  {
    tf2::Vector3 tangent(end.x - start.x, end.y - start.y, end.z - start.z);
    if (tangent.length2() < kTinyValue) {
      throw std::runtime_error("相邻路径点过近，无法生成有效直线段姿态。");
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

  // 姿态不确定时，不直接固定一个姿态，而是围绕线段切向方向做一圈 roll 采样。
  // 这样可以在保持直线加工方向不变的前提下，搜索更容易避碰、IK 更稳定的姿态。
  std::vector<geometry_msgs::msg::Quaternion> sampleSegmentOrientations(const geometry_msgs::msg::Point& start,
                                                                        const geometry_msgs::msg::Point& end) const
  {
    std::vector<geometry_msgs::msg::Quaternion> samples;
    const int sample_count = std::max(1, num_roll_samples_);
    samples.reserve(static_cast<std::size_t>(sample_count));

    const tf2::Quaternion base_orientation = buildBaseOrientation(start, end);
    for (int sample_index = 0; sample_index < sample_count; ++sample_index) {
      const double ratio = static_cast<double>(sample_index) / static_cast<double>(sample_count);
      const double roll = -kPi + 2.0 * kPi * ratio;

      tf2::Quaternion local_roll;
      local_roll.setRPY(roll, 0.0, 0.0);
      local_roll.normalize();

      tf2::Quaternion candidate = base_orientation * local_roll * tool_offset_;
      candidate.normalize();
      samples.push_back(toQuaternionMsg(candidate));
    }

    return samples;
  }

  // 将一条物理线段离散成若干带统一姿态的笛卡尔 waypoint。
  // 注意这里只生成该段的“直线部分”，不负责前一姿态到该段起点的过渡。
  std::vector<geometry_msgs::msg::Pose> buildLinearWaypoints(const geometry_msgs::msg::Point& start,
                                                             const geometry_msgs::msg::Point& end,
                                                             const geometry_msgs::msg::Quaternion& orientation) const
  {
    const double segment_length = pointDistance(start, end);
    const double step = std::max(cartesian_step_, interpolation_step_);
    const std::size_t interval_count = static_cast<std::size_t>(
      std::max(1.0, std::ceil(segment_length / std::max(step, kTinyValue))));

    std::vector<geometry_msgs::msg::Pose> waypoints;
    waypoints.reserve(interval_count);
    for (std::size_t index = 1; index <= interval_count; ++index) {
      const double ratio = static_cast<double>(index) / static_cast<double>(interval_count);
      geometry_msgs::msg::Point point;
      point.x = start.x + (end.x - start.x) * ratio;
      point.y = start.y + (end.y - start.y) * ratio;
      point.z = start.z + (end.z - start.z) * ratio;
      waypoints.push_back(makePose(point, orientation));
    }

    return waypoints;
  }

  // 用 CHOMP 从给定起始状态规划到目标位姿。
  // 这个函数主要负责“首段到首点”以及“换姿态但仍需无碰撞到达下一段起点”的过渡。
  std::optional<Plan> planChompPoseFromState(const moveit::core::RobotState& start_state,
                                             const geometry_msgs::msg::Pose& target_pose)
  {
    move_group_->setPlanningPipelineId(planning_pipeline_id_);
    move_group_->setPlanningTime(planning_time_);
    move_group_->setNumPlanningAttempts(std::max(1, num_planning_attempts_));
    move_group_->setGoalPositionTolerance(goal_position_tolerance_);
    move_group_->setGoalOrientationTolerance(goal_orientation_tolerance_);
    move_group_->setStartState(start_state);
    move_group_->clearPoseTargets();

    if (!move_group_->setPoseTarget(target_pose, end_effector_link_)) {
      move_group_->clearPoseTargets();
      return std::nullopt;
    }

    Plan plan;
    const auto result = move_group_->plan(plan);
    move_group_->clearPoseTargets();

    if (result != moveit::core::MoveItErrorCode::SUCCESS ||
        plan.trajectory.joint_trajectory.points.empty()) {
      return std::nullopt;
    }

    return plan;
  }

  // 对单条线段做完整评估：
  // 1. 采样候选姿态
  // 2. 如果当前姿态不满足该段要求，先用 CHOMP 规划到该段起点
  // 3. 在该姿态下计算带避碰的直线笛卡尔轨迹
  // 4. 从所有可行候选中选总代价最低的一个
  std::optional<SegmentCandidate> evaluateSegment(const moveit::core::RobotState& start_state,
                                                  const geometry_msgs::msg::Point& start_point,
                                                  const geometry_msgs::msg::Point& end_point,
                                                  std::size_t segment_index)
  {
    const auto segment_begin = std::chrono::steady_clock::now();
    const auto start_pose = poseFromState(start_state);
    const auto orientation_samples = sampleSegmentOrientations(start_point, end_point);

    RCLCPP_INFO(get_logger(),
                "开始求解第 %zu 段：起点=(%.3f, %.3f, %.3f)，终点=(%.3f, %.3f, %.3f)，候选姿态数=%zu。",
                segment_index,
                start_point.x,
                start_point.y,
                start_point.z,
                end_point.x,
                end_point.y,
                end_point.z,
                orientation_samples.size());

    std::optional<SegmentCandidate> best_candidate;
    double best_score = std::numeric_limits<double>::infinity();

    for (std::size_t sample_index = 0; sample_index < orientation_samples.size(); ++sample_index) {
      const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - segment_begin).count();
      if (elapsed > max_segment_planning_seconds_) {
        RCLCPP_WARN(get_logger(),
                    "第 %zu 段已达到规划时限 %.2fs，提前结束当前线段搜索。",
                    segment_index,
                    max_segment_planning_seconds_);
        break;
      }

      const auto& orientation = orientation_samples[sample_index];
      RCLCPP_INFO(get_logger(),
                  "第 %zu 段开始评估姿态候选 %zu/%zu。",
                  segment_index,
                  sample_index + 1,
                  orientation_samples.size());

      SegmentCandidate candidate;
      candidate.orientation = orientation;

      moveit::core::RobotState transition_end_state(start_state);
      const auto target_start_pose = makePose(start_point, orientation);

      // 如果当前 TCP 还没有处在该线段起点且姿态不对，先插入一段 CHOMP 过渡。
      if (!isSamePose(start_pose, target_start_pose)) {
        const auto transition_begin = std::chrono::steady_clock::now();
        auto transition_plan = planChompPoseFromState(start_state, target_start_pose);
        if (!transition_plan) {
          const double transition_elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - transition_begin).count();
          RCLCPP_WARN(get_logger(),
                      "第 %zu 段姿态候选 %zu/%zu 的 CHOMP 过渡失败，耗时 %.2fs。",
                      segment_index,
                      sample_index + 1,
                      orientation_samples.size(),
                      transition_elapsed);
          continue;
        }

        const double transition_elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - transition_begin).count();
        RCLCPP_INFO(get_logger(),
                    "第 %zu 段姿态候选 %zu/%zu 的 CHOMP 过渡成功，耗时 %.2fs。",
                    segment_index,
                    sample_index + 1,
                    orientation_samples.size(),
                    transition_elapsed);

        transition_end_state = buildEndStateFromTrajectory(start_state, transition_plan->trajectory);
        candidate.transition_plan = *transition_plan;
      }

      // 后续正式加工段必须是直线，因此这里固定姿态后只接受 Cartesian 直线结果。
      move_group_->setStartState(transition_end_state);

      moveit_msgs::msg::RobotTrajectory linear_trajectory;
      moveit_msgs::msg::MoveItErrorCodes error_code;
      const auto line_waypoints = buildLinearWaypoints(start_point, end_point, orientation);
      const auto cartesian_begin = std::chrono::steady_clock::now();
      const double fraction = move_group_->computeCartesianPath(
        line_waypoints, cartesian_step_, linear_trajectory, true, &error_code);
      const double cartesian_elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - cartesian_begin).count();

      if (fraction < min_cartesian_fraction_ ||
          linear_trajectory.joint_trajectory.points.empty() ||
          error_code.val != moveit_msgs::msg::MoveItErrorCodes::SUCCESS) {
        RCLCPP_WARN(get_logger(),
                    "第 %zu 段姿态候选 %zu/%zu 的直线段失败：fraction=%.3f, error_code=%d, 耗时 %.2fs。",
                    segment_index,
                    sample_index + 1,
                    orientation_samples.size(),
                    fraction,
                    error_code.val,
                    cartesian_elapsed);
        continue;
      }

      RCLCPP_INFO(get_logger(),
                  "第 %zu 段姿态候选 %zu/%zu 的直线段成功：fraction=%.3f，耗时 %.2fs。",
                  segment_index,
                  sample_index + 1,
                  orientation_samples.size(),
                  fraction,
                  cartesian_elapsed);

      // 代价同时考虑过渡成本、直线段成本和姿态连续性，优先选更顺的解。
      const double transition_cost = candidate.transition_plan
                                       ? computeTrajectoryCost(candidate.transition_plan->trajectory)
                                       : 0.0;
      const double linear_cost = computeTrajectoryCost(linear_trajectory);
      const double continuity_cost = quaternionAngularDistance(start_pose.orientation, orientation);
      const double score = transition_cost + linear_cost + continuity_cost + (1.0 - fraction) * 100.0;

      candidate.linear_trajectory = linear_trajectory;
      candidate.fraction = fraction;
      candidate.score = score;

      if (!best_candidate || score < best_score) {
        best_score = score;
        best_candidate = candidate;
      }
    }

    move_group_->setStartStateToCurrentState();

    if (best_candidate) {
      RCLCPP_INFO(get_logger(),
                  "第 %zu 段找到可行姿态，fraction=%.3f, score=%.4f%s",
                  segment_index,
                  best_candidate->fraction,
                  best_candidate->score,
                  best_candidate->transition_plan ? ", 包含 CHOMP 过渡" : ", 当前姿态可直接进入直线段");
    }

    return best_candidate;
  }

  std::optional<moveit::core::RobotState> fetchCurrentState() const
  {
    if (!move_group_ || !state_monitor_) {
      return std::nullopt;
    }

    // 先尝试 MoveGroupInterface 默认路径；它要求状态时间戳必须比“当前 now”更晚。
    if (const auto state = move_group_->getCurrentState(current_state_wait_seconds_)) {
      moveit::core::RobotState state_copy(*state);
      state_copy.update();
      return state_copy;
    }

    // 如果上面的严格时间戳语义失败，则退回到共享的状态监视器：
    // 只要该状态完整、且年龄足够新，就允许继续规划。
    const bool has_complete_state = state_monitor_->waitForCompleteState(planning_group_, current_state_wait_seconds_);
    const auto [fallback_state, fallback_stamp] = state_monitor_->getCurrentStateAndTime();
    if (!has_complete_state || !fallback_state) {
      RCLCPP_ERROR(get_logger(),
                   "无法读取完整机器人状态。请检查 /joint_states 是否包含规划组 %s 的全部关节。",
                   planning_group_.c_str());
      return std::nullopt;
    }

    const double age = (now() - fallback_stamp).seconds();
    const double heartbeat_age = jointStateHeartbeatAgeSeconds();
    if (age > max_state_age_seconds_) {
      if (heartbeat_age <= joint_state_heartbeat_age_seconds_) {
        RCLCPP_WARN(get_logger(),
                    "最近完整机器人状态时间戳偏旧：state_age=%.6fs，但 /joint_states 仍在持续更新"
                    "（heartbeat_age=%.6fs）。将复用最近一份完整状态继续规划。"
                    "这通常说明 MoveIt 的严格 current-state 判定没有等到“更新于 now 的状态”，"
                    "并不一定表示 joint_states 发布异常。",
                    age,
                    heartbeat_age);
        moveit::core::RobotState state_copy(*fallback_state);
        state_copy.update();
        return state_copy;
      }

      RCLCPP_ERROR(get_logger(),
                   "拿到了机器人状态，但时间戳太旧：state_age=%.6fs，允许上限=%.6fs，"
                   "/joint_states 心跳年龄=%.6fs。"
                   "这通常说明 joint_states 停止更新、时间不同步，或状态监视器没有继续收到回调。",
                   age,
                   max_state_age_seconds_,
                   heartbeat_age);
      return std::nullopt;
    }

    RCLCPP_WARN(get_logger(),
                "MoveGroupInterface 未拿到“比当前请求更晚”的状态，已退回使用最近一次完整状态。"
                "state_age=%.6fs。若该警告频繁出现，请检查 /joint_states 的 header.stamp 是否持续递增。",
                age);
    moveit::core::RobotState state_copy(*fallback_state);
    state_copy.update();
    return state_copy;
  }

  void jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr message)
  {
    last_joint_state_msg_stamp_ns_.store(rclcpp::Time(message->header.stamp).nanoseconds(), std::memory_order_relaxed);
    last_joint_state_wall_time_ns_.store(now().nanoseconds(), std::memory_order_relaxed);
  }

  double jointStateHeartbeatAgeSeconds() const
  {
    const int64_t last_wall_time_ns = last_joint_state_wall_time_ns_.load(std::memory_order_relaxed);
    if (last_wall_time_ns == 0) {
      return std::numeric_limits<double>::infinity();
    }

    const int64_t age_ns = now().nanoseconds() - last_wall_time_ns;
    return static_cast<double>(age_ns) * 1e-9;
  }

  // 执行顺序固定为：先过渡，再走直线段。
  bool executeSegmentPlan(const SegmentCandidate& candidate, std::size_t segment_index)
  {
    if (candidate.transition_plan) {
      const auto transition_result = move_group_->execute(*candidate.transition_plan);
      move_group_->stop();
      if (transition_result != moveit::core::MoveItErrorCode::SUCCESS) {
        RCLCPP_ERROR(get_logger(), "第 %zu 段的 CHOMP 过渡轨迹执行失败。", segment_index);
        return false;
      }
    }

    const auto linear_result = move_group_->execute(candidate.linear_trajectory);
    move_group_->stop();
    if (linear_result != moveit::core::MoveItErrorCode::SUCCESS) {
      RCLCPP_ERROR(get_logger(), "第 %zu 段的直线轨迹执行失败。", segment_index);
      return false;
    }

    return true;
  }

  // 收到整条任务后，按物理线段逐段求解并执行。
  // 第 0 段天然包含“到达第一个点”的问题，因此会走 CHOMP；后续段则保持直线加工约束。
  void processWaypointsTask(geometry_msgs::msg::PoseArray message)
  {
    const auto reset_guard = std::shared_ptr<void>(nullptr, [this](void*) {
      move_group_->clearPoseTargets();
      move_group_->setStartStateToCurrentState();
      task_running_.store(false);
    });

    const auto physical_points = collapsePhysicalPoints(message);
    if (physical_points.size() < 2) {
      RCLCPP_ERROR(get_logger(), "有效物理点不足 2 个，无法生成全局路径。请只发送空间点列，不要只发空姿态。" );
      return;
    }

    const std::string target_frame = message.header.frame_id.empty()
                                       ? pose_reference_frame_
                                       : message.header.frame_id;
    move_group_->setPoseReferenceFrame(target_frame);

    RCLCPP_INFO(get_logger(),
                "收到任务：输入姿态点=%zu，去重后物理点=%zu，参考坐标系=%s。"
                "注意：输入 orientation 会被忽略，姿态由程序自动优化。首段用 CHOMP，后续各段保持直线并避碰。",
                message.poses.size(),
                physical_points.size(),
                target_frame.c_str());

    // 逐段执行的好处是：每一段都可以重新优化姿态，并严格检查该段直线是否可行。
    for (std::size_t segment_index = 0; segment_index + 1 < physical_points.size(); ++segment_index) {
      const auto current_state = fetchCurrentState();
      if (!current_state) {
        RCLCPP_ERROR(get_logger(),
                     "无法读取当前机器人状态，任务终止。"
                     "如果 /joint_states 在持续发布，请重点检查其 header.stamp 是否持续递增。");
        return;
      }

      auto candidate = evaluateSegment(*current_state,
                                       physical_points[segment_index],
                                       physical_points[segment_index + 1],
                                       segment_index);
      if (!candidate) {
        RCLCPP_ERROR(get_logger(),
                     "第 %zu 段无法找到同时满足 CHOMP 到位、姿态优化、直线段避碰 的解。请检查点位是否超出工作空间，或确认 MoveIt 已加载 chomp 管线。",
                     segment_index);
        return;
      }

      if (!executeSegmentPlan(*candidate, segment_index)) {
        return;
      }
    }

    RCLCPP_INFO(get_logger(), "整条多点路径执行完成。");
  }

  void waypointsCallback(const geometry_msgs::msg::PoseArray::SharedPtr message)
  {
    if (!move_group_) {
      RCLCPP_ERROR(get_logger(), "MoveGroup 尚未初始化，忽略当前任务。");
      return;
    }

    bool expected = false;
    if (!task_running_.compare_exchange_strong(expected, true)) {
      RCLCPP_WARN(get_logger(), "当前已有任务在执行，忽略新收到的点列。");
      return;
    }

    // 这里必须快速返回；否则同节点中的 current_state_monitor 和 /joint_states 回调
    // 会因为默认互斥回调组被长时间占用，导致看起来像“状态停止更新”。
    std::thread([this, message_copy = *message]() mutable {
      processWaypointsTask(std::move(message_copy));
    }).detach();
  }

  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr waypoint_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  std::shared_ptr<moveit::planning_interface::MoveGroupInterface> move_group_;
  planning_scene_monitor::CurrentStateMonitorPtr state_monitor_;
  std::atomic_bool task_running_{ false };
  std::atomic<int64_t> last_joint_state_msg_stamp_ns_{ 0 };
  std::atomic<int64_t> last_joint_state_wall_time_ns_{ 0 };

  std::string planning_group_;
  std::string requested_end_effector_link_;
  std::string end_effector_link_;
  std::string planning_pipeline_id_;
  std::string target_topic_;
  std::string pose_reference_frame_;
  double planning_time_;
  int num_planning_attempts_;
  double cartesian_step_;
  double interpolation_step_;
  double min_cartesian_fraction_;
  int num_roll_samples_;
  double max_velocity_scale_;
  double max_acceleration_scale_;
  double current_state_wait_seconds_;
  double max_state_age_seconds_;
  double joint_state_heartbeat_age_seconds_;
  double max_segment_planning_seconds_;
  double goal_position_tolerance_;
  double goal_orientation_tolerance_;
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

    auto node = std::make_shared<ChompGlobalWaypointNode>(options);

    // MultiThreadedExecutor 可避免 MoveGroupInterface 与订阅回调阻塞在同一线程。
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    std::thread spin_thread([&executor]() { executor.spin(); });

    // MoveGroup 在主函数里初始化，再交给节点使用，便于保持订阅器和规划器职责清晰。
    auto move_group = std::make_shared<moveit::planning_interface::MoveGroupInterface>(
      node,
      node->planningGroup());
    node->setMoveGroup(move_group);

    spin_thread.join();
  } catch (const std::exception& exception) {
    RCLCPP_FATAL(rclcpp::get_logger("chomp_global_waypoint_node"), "节点启动失败: %s", exception.what());
    rclcpp::shutdown();
    return 1;
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("chomp_global_waypoint_node"), "节点启动失败: 未知异常");
    rclcpp::shutdown();
    return 1;
  }

  rclcpp::shutdown();
  return 0;
}