#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <optional>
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
#include <moveit/task_constructor/container.h>
#include <moveit/task_constructor/stages/compute_ik.h>
#include <moveit/task_constructor/stages/connect.h>
#include <moveit/task_constructor/solvers/cartesian_path.h>
#include <moveit/task_constructor/solvers/pipeline_planner.h>
#include <moveit/task_constructor/stages/current_state.h>
#include <moveit/task_constructor/stages/generate_pose.h>
#include <moveit/task_constructor/stages/move_to.h>
#include <moveit/task_constructor/task.h>
#include <rclcpp/rclcpp.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Vector3.hpp>

namespace mtc = moveit::task_constructor;

namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kTinyValue = 1e-6;
constexpr double kDuplicatePointDistance = 1e-4;

// 这个帮助函数用于把 tf2 的四元数转成 ROS 消息四元数。
// 之所以单独抽出来，是为了让后面的姿态采样逻辑只关心“怎么采样”，
// 而不用在每个地方都重复写字段拷贝代码。
geometry_msgs::msg::Quaternion toQuaternionMsg(const tf2::Quaternion& quaternion)
{
  geometry_msgs::msg::Quaternion message;
  message.x = quaternion.x();
  message.y = quaternion.y();
  message.z = quaternion.z();
  message.w = quaternion.w();
  return message;
}

// 计算两个空间点之间的欧氏距离。
// 这个函数有两个用途：
// 1. 过滤掉重复或过近的输入点；
// 2. 作为后续判断某个线段是否有效的基础。
double pointDistance(const geometry_msgs::msg::Point& lhs, const geometry_msgs::msg::Point& rhs)
{
  const double dx = lhs.x - rhs.x;
  const double dy = lhs.y - rhs.y;
  const double dz = lhs.z - rhs.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// 如果用户没有给出有效参考轴，或者给出的参考轴长度太小，
// 就回退到一个稳定的默认方向，避免后续姿态构造时出现零向量。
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

// 让采样顺序优先从“接近 0 偏转”的候选开始。
// 这样在只需要第一条完整解时，MTC 更容易先命中较自然、较平滑的姿态分支，
// 而不是把大量时间花在极端 roll / pitch 组合上。
std::vector<double> buildCenteredPitchSamples(int pitch_count, double pitch_range_rad)
{
  std::vector<double> values;
  values.reserve(static_cast<std::size_t>(std::max(1, pitch_count)));

  if (pitch_count <= 1) {
    values.push_back(0.0);
    return values;
  }

  for (int pitch_index = 0; pitch_index < pitch_count; ++pitch_index) {
    const double pitch_ratio = static_cast<double>(pitch_index) / static_cast<double>(pitch_count - 1);
    values.push_back(-pitch_range_rad + 2.0 * pitch_range_rad * pitch_ratio);
  }

  std::stable_sort(values.begin(), values.end(), [](double lhs, double rhs) {
    const double lhs_abs = std::abs(lhs);
    const double rhs_abs = std::abs(rhs);
    if (std::abs(lhs_abs - rhs_abs) < kTinyValue) {
      return lhs > rhs;
    }
    return lhs_abs < rhs_abs;
  });

  return values;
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
}  // namespace

class MtcLinearWaypointNode : public rclcpp::Node
{
public:
  // Task 是 MTC 的根对象。
  // 我们把它作为类成员保存下来，原因是：
  // 1. 规划结果和 introspection 数据需要在规划结束后继续存活；
  // 2. RViz 的 Motion Planning Tasks 面板要读取这个任务树和解。
  using Task = mtc::Task;

  explicit MtcLinearWaypointNode(const rclcpp::NodeOptions& options)
  : Node("mtc_linear_waypoint_node", options)
  {
    // 这几项参数描述“机器人和话题怎么接”。
    planning_group_ = getOrDeclareParameter<std::string>("planning_group", "whole");
    end_effector_link_ = getOrDeclareParameter<std::string>("end_effector_link", "eef");
    target_topic_ = getOrDeclareParameter<std::string>("target_topic", "/task_waypoints");
    pose_reference_frame_ = getOrDeclareParameter<std::string>("pose_reference_frame", "world");

    // 这几项参数决定 MTC 任务本身的求解规模和鲁棒性。
    num_roll_samples_ = getOrDeclareParameter<int>("num_roll_samples", 16);
    num_pitch_samples_ = getOrDeclareParameter<int>("num_pitch_samples", 3);
    pitch_range_degrees_ = getOrDeclareParameter<double>("pitch_range_degrees", 15.0);
    max_solutions_ = getOrDeclareParameter<int>("max_solutions", 1);
    stage_timeout_seconds_ = getOrDeclareParameter<double>("stage_timeout_seconds", 10.0);
    enable_local_reseed_ = getOrDeclareParameter<bool>("enable_local_reseed", true);
    local_reseed_max_ik_solutions_ = getOrDeclareParameter<int>("local_reseed_max_ik_solutions", 4);
    local_reseed_min_solution_distance_ =
      getOrDeclareParameter<double>("local_reseed_min_solution_distance", 0.1);

    // 这几项参数控制直线规划器的离散精度与接受阈值。
    cartesian_step_ = getOrDeclareParameter<double>("cartesian_step", 0.005);
    cartesian_min_fraction_ = getOrDeclareParameter<double>("cartesian_min_fraction", 0.98);
    max_velocity_scale_ = getOrDeclareParameter<double>("max_velocity_scale", 0.1);
    max_acceleration_scale_ = getOrDeclareParameter<double>("max_acceleration_scale", 0.1);

    // 这两项参数用于把“路径方向”映射成“工具姿态候选”。
    orientation_reference_axis_ = getOrDeclareParameter<std::vector<double>>(
      "orientation_reference_axis", std::vector<double>{0.0, 0.0, -1.0});
    tool_rpy_offset_ = getOrDeclareParameter<std::vector<double>>(
      "tool_rpy_offset", std::vector<double>{0.0, 0.0, 0.0});

    // 是否自动执行默认关闭。
    // 这是刻意这么设计的：
    // 1. 你的需求是先把任务规划出来；
    // 2. 后续希望在 RViz 的 Motion Planning Tasks 面板里逐步查看和执行；
    // 3. 因此节点默认只“规划 + 发布解”，不直接抢着执行。
    auto_execute_ = getOrDeclareParameter<bool>("auto_execute", false);

    // 工具姿态补偿单独提前算好，后面采样候选姿态时直接乘上去。
    if (tool_rpy_offset_.size() == 3) {
      tool_offset_.setRPY(tool_rpy_offset_[0], tool_rpy_offset_[1], tool_rpy_offset_[2]);
      tool_offset_.normalize();
    } else {
      tool_offset_.setRPY(0.0, 0.0, 0.0);
    }

    // 这里订阅用户输入的轨迹点序列。
    // 注意：消息类型虽然还是 PoseArray，但本节点会显式忽略输入里的 orientation。
    waypoint_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
      target_topic_,
      10,
      std::bind(&MtcLinearWaypointNode::waypointsCallback, this, std::placeholders::_1));

    RCLCPP_INFO(
      get_logger(),
      "MTC 节点已启动：监听 %s，规划组=%s，末端链路=%s，本地点重播种=%s，局部 IK 解上限=%d。",
      target_topic_.c_str(),
      planning_group_.c_str(),
      end_effector_link_.c_str(),
      enable_local_reseed_ ? "开启" : "关闭",
      local_reseed_max_ik_solutions_);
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

  // 上游如果传来了重复位置点，MTC 会白白多出无意义阶段。
  // 因此这里先做一次位置去重，把“同一个物理点的占位姿态消息”折叠掉。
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

  // 根据点索引选取一个“代表这一点姿态期望方向”的参考线段。
  // 这里用的是一个简单但实用的规则：
  // 1. 不是最后一个点时，用“当前点 -> 下一个点”的方向；
  // 2. 最后一个点没有下一个点，就退回到“前一个点 -> 当前点”的方向。
  // 这样做的好处是：
  // 1. 中间点的姿态更偏向后续加工方向；
  // 2. 代码足够简洁，后续也便于换成本地切线/平滑切线策略。
  std::pair<geometry_msgs::msg::Point, geometry_msgs::msg::Point> referenceSegmentForPoint(
    std::size_t index,
    const std::vector<geometry_msgs::msg::Point>& points) const
  {
    if (index + 1 < points.size()) {
      return { points[index], points[index + 1] };
    }

    return { points[index - 1], points[index] };
  }

  // 先根据一条参考线段构造“工具大方向朝向线段切向”的基础姿态。
  // 这个基础姿态还不是最终姿态，后面会围绕切向继续做 roll 采样。
  tf2::Quaternion buildBaseOrientation(const geometry_msgs::msg::Point& from,
                                       const geometry_msgs::msg::Point& to) const
  {
    tf2::Vector3 tangent(to.x - from.x, to.y - from.y, to.z - from.z);
    if (tangent.length2() < kTinyValue) {
      throw std::runtime_error("存在重复点或过近点，无法构造稳定姿态参考方向。");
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

  // 对每个路径点，围绕参考切向做 roll × pitch 网格采样，生成更多姿态候选。
  // roll 在全圆均匀分布；pitch 在 ±pitch_range_degrees_ 范围内线性分布。
  // 这些候选会被塞进 MTC Alternatives 容器，只要任意一个可行，MTC 就保留。
  std::vector<geometry_msgs::msg::Quaternion> sampleOrientationCandidates(
    std::size_t point_index,
    const std::vector<geometry_msgs::msg::Point>& points) const
  {
    const auto [from, to] = referenceSegmentForPoint(point_index, points);
    const tf2::Quaternion base_orientation = buildBaseOrientation(from, to);

    const int roll_count = std::max(1, num_roll_samples_);
    const int pitch_count = std::max(1, num_pitch_samples_);
    const double pitch_range_rad = pitch_range_degrees_ * kPi / 180.0;
    const auto pitch_samples = buildCenteredPitchSamples(pitch_count, pitch_range_rad);
    const auto roll_samples = buildCenteredRollSamples(roll_count);

    std::vector<geometry_msgs::msg::Quaternion> candidates;
    candidates.reserve(static_cast<std::size_t>(roll_count * pitch_count));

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

  // MTC 的 CartesianPath 求解器负责“线性笛卡尔插补 + 碰撞检查 + 最小覆盖率要求”。
  // 我们把它单独封成方法，是为了后面如果要统一调整步长、速度、最小覆盖率，
  // 只需要改这一处。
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
  // 第一个点不需要走直线，用 PipelinePlanner（默认 OMPL）做自由空间规划。
  // 这样只要 IK 可解、无碰撞，就能规划到达，大幅提高第一点的成功率。
  std::shared_ptr<mtc::solvers::PipelinePlanner> createFreePlanner() const
  {
    auto planner = std::make_shared<mtc::solvers::PipelinePlanner>(
      std::shared_ptr<rclcpp::Node>(const_cast<MtcLinearWaypointNode*>(this), [](rclcpp::Node*) {}));
    planner->setMaxVelocityScalingFactor(max_velocity_scale_);
    planner->setMaxAccelerationScalingFactor(max_acceleration_scale_);
    return planner;
  }

  std::unique_ptr<mtc::stages::MoveTo> createMoveToPoseStage(
    const std::string& name,
    const geometry_msgs::msg::PoseStamped& target_pose,
    const std::shared_ptr<mtc::solvers::PlannerInterface>& planner,
    const std::string& marker_ns) const
  {
    auto move_stage = std::make_unique<mtc::stages::MoveTo>(name, planner);
    move_stage->setGroup(planning_group_);
    move_stage->setIKFrame(end_effector_link_);
    move_stage->setGoal(target_pose);
    move_stage->setTimeout(stage_timeout_seconds_);
    move_stage->properties().set("marker_ns", marker_ns);
    return move_stage;
  }

  std::unique_ptr<mtc::stages::ComputeIK> createLocalReseedIkStage(
    std::size_t point_index,
    std::size_t candidate_index,
    mtc::Stage* monitored_stage,
    const geometry_msgs::msg::PoseStamped& reseed_pose) const
  {
    auto generator = std::make_unique<mtc::stages::GeneratePose>(
      "local_reseed_pose_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index));
    generator->setMonitoredStage(monitored_stage);
    generator->setPose(reseed_pose);

    auto ik_stage = std::make_unique<mtc::stages::ComputeIK>(
      "local_reseed_ik_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index),
      std::move(generator));
    ik_stage->setGroup(planning_group_);
    ik_stage->setIKFrame(end_effector_link_);
    ik_stage->setTimeout(stage_timeout_seconds_);
    ik_stage->setMaxIKSolutions(static_cast<std::uint32_t>(std::max(2, local_reseed_max_ik_solutions_)));
    ik_stage->setMinSolutionDistance(local_reseed_min_solution_distance_);
    ik_stage->properties().configureInitFrom(mtc::Stage::INTERFACE, { "target_pose" });
    ik_stage->properties().set("marker_ns", std::string("mtc_waypoint_local_reseed"));
    return ik_stage;
  }

  std::unique_ptr<mtc::SerialContainer> createInitialReachStage(
    std::size_t point_index,
    std::size_t candidate_index,
    mtc::Stage* monitored_stage,
    const geometry_msgs::msg::PoseStamped& target_pose,
    const std::shared_ptr<mtc::solvers::PipelinePlanner>& free_planner) const
  {
    auto sequence = std::make_unique<mtc::SerialContainer>(
      "free_to_point_via_ik_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index));

    auto connect_stage = std::make_unique<mtc::stages::Connect>(
      "free_to_point_connect_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index),
      mtc::stages::Connect::GroupPlannerVector{ { planning_group_, free_planner } });
    connect_stage->setTimeout(stage_timeout_seconds_);
    connect_stage->properties().set("marker_ns", std::string("mtc_waypoint_path"));
    sequence->add(std::move(connect_stage));

    auto ik_stage = std::make_unique<mtc::stages::ComputeIK>(
      "free_to_point_ik_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index),
      std::make_unique<mtc::stages::GeneratePose>(
        "free_to_point_pose_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index)));
    auto* generator = static_cast<mtc::stages::GeneratePose*>(ik_stage->wrapped());
    generator->setMonitoredStage(monitored_stage);
    generator->setPose(target_pose);

    ik_stage->setGroup(planning_group_);
    ik_stage->setIKFrame(end_effector_link_);
    ik_stage->setTimeout(stage_timeout_seconds_);
    ik_stage->setMaxIKSolutions(static_cast<std::uint32_t>(std::max(2, local_reseed_max_ik_solutions_)));
    ik_stage->setMinSolutionDistance(local_reseed_min_solution_distance_);
    ik_stage->properties().configureInitFrom(mtc::Stage::INTERFACE, { "target_pose" });
    ik_stage->properties().set("marker_ns", std::string("mtc_waypoint_path"));
    sequence->add(std::move(ik_stage));

    return sequence;
  }

  std::unique_ptr<mtc::SerialContainer> createLocalReseedThenMoveStage(
    std::size_t point_index,
    std::size_t candidate_index,
    const geometry_msgs::msg::Point& current_point,
    const geometry_msgs::msg::PoseStamped& target_pose,
    const std::shared_ptr<mtc::solvers::CartesianPath>& cartesian_planner,
    const std::shared_ptr<mtc::solvers::PipelinePlanner>& free_planner) const
  {
    auto sequence = std::make_unique<mtc::SerialContainer>(
      "local_reseed_then_linear_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index));

    geometry_msgs::msg::PoseStamped reseed_pose = target_pose;
    reseed_pose.pose.position = current_point;

    auto connect_stage = std::make_unique<mtc::stages::Connect>(
      "local_reseed_connect_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index),
      mtc::stages::Connect::GroupPlannerVector{ { planning_group_, free_planner } });
    mtc::Stage* connect_stage_ptr = connect_stage.get();
    connect_stage->setTimeout(stage_timeout_seconds_);
    connect_stage->properties().set("marker_ns", std::string("mtc_waypoint_local_reseed"));
    sequence->add(std::move(connect_stage));

    sequence->add(createLocalReseedIkStage(point_index, candidate_index, connect_stage_ptr, reseed_pose));
    sequence->add(createMoveToPoseStage(
      "linear_after_local_reseed_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index),
      target_pose,
      std::static_pointer_cast<mtc::solvers::PlannerInterface>(cartesian_planner),
      "mtc_waypoint_path"));

    return sequence;
  }

  // 这里不能用 Fallbacks 包裹 MoveTo 这类 propagator 阶段。
  // 原因是 MTC 的 Fallbacks 对 propagator 的“失败解”也会记成当前 job 已有解，
  // 从而不再继续尝试后续候选，导致首个失败候选直接卡死整个点。
  // 因此这里回到 Alternatives，让所有候选都能被真正枚举。
  std::unique_ptr<mtc::Alternatives> createPointAlternativesStage(
    std::size_t point_index,
    const std::vector<geometry_msgs::msg::Point>& points,
    const std::string& frame_id,
    mtc::Stage* initial_monitor_stage,
    const std::shared_ptr<mtc::solvers::CartesianPath>& cartesian_planner,
    const std::shared_ptr<mtc::solvers::PipelinePlanner>& free_planner,
    bool use_free_planner) const
  {
    auto alternatives = std::make_unique<mtc::Alternatives>(
      "point_" + std::to_string(point_index) + "_alternatives");

    const auto orientation_candidates = sampleOrientationCandidates(point_index, points);
    const auto& point = points[point_index];

    for (std::size_t candidate_index = 0; candidate_index < orientation_candidates.size(); ++candidate_index) {
      geometry_msgs::msg::PoseStamped target_pose;
      target_pose.header.frame_id = frame_id;
      target_pose.pose.position = point;
      target_pose.pose.orientation = orientation_candidates[candidate_index];

      if (use_free_planner) {
        alternatives->add(createInitialReachStage(
          point_index,
          candidate_index,
          initial_monitor_stage,
          target_pose,
          free_planner));
        continue;
      }

      alternatives->add(createMoveToPoseStage(
        "linear_to_point_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index),
        target_pose,
        std::static_pointer_cast<mtc::solvers::PlannerInterface>(cartesian_planner),
        "mtc_waypoint_path"));

      if (enable_local_reseed_ && point_index > 0) {
        alternatives->add(createLocalReseedThenMoveStage(
          point_index,
          candidate_index,
          points[point_index - 1],
          target_pose,
          cartesian_planner,
          free_planner));
      }
    }

    return alternatives;
  }

  // 这个方法负责真正组装整棵 MTC 任务树。
  // 任务结构非常直接：
  // 1. CurrentState 作为起点；
  // 2. 每个路径点对应一个 Alternatives 容器；
  // 3. 每个 Alternatives 容器里包含“直接到点”和“局部重播种后到点”的候选分支。
  // 这样一来，只有当每个点都至少有一个姿态候选可与前后阶段连成完整路径时，
  // 整个任务才会成功产生解。
  Task createTask(const std::vector<geometry_msgs::msg::Point>& points, const std::string& frame_id) const
  {
    Task task;
    task.setName("linear waypoint mtc task");
    task.loadRobotModel(std::shared_ptr<rclcpp::Node>(const_cast<MtcLinearWaypointNode*>(this), [](rclcpp::Node*) {}));

    // 这些属性不是所有 stage 都必须读，但统一挂在 task 根上可以让后续扩展更方便。
    task.setProperty("group", planning_group_);
    task.setProperty("ik_frame", end_effector_link_);
    task.enableIntrospection(true);

    auto current_state = std::make_unique<mtc::stages::CurrentState>("current_state");
    mtc::Stage* current_state_ptr = current_state.get();
    task.add(std::move(current_state));

    const auto cartesian_planner = createCartesianPlanner();
    // 第一个点用自由规划器，不要求直线运动，只要能到达即可。
    const auto free_planner = createFreePlanner();

    for (std::size_t point_index = 0; point_index < points.size(); ++point_index) {
      const bool use_free = (point_index == 0);
      task.add(createPointAlternativesStage(
        point_index,
        points,
        frame_id,
        current_state_ptr,
        cartesian_planner,
        free_planner,
        use_free));
    }

    return task;
  }

  // 这个方法把“初始化 + 求解 + 发布解 + 可选执行”串在一起。
  // 其中最关键的一点是：
  // 只有当整棵任务树完整求通时，才会把最优解发布到 introspection；
  // 否则会输出 explainFailure，方便你在 RViz 和日志里一起定位失败阶段。
  void planTaskForWaypoints(geometry_msgs::msg::PoseArray message)
  {
    const auto reset_guard = std::shared_ptr<void>(nullptr, [this](void*) {
      task_running_.store(false);
    });

    const auto physical_points = collapsePhysicalPoints(message);
    if (physical_points.size() < 2) {
      RCLCPP_ERROR(get_logger(), "有效物理点少于 2 个，无法构造一条有意义的 MTC 路径任务。");
      return;
    }

    const std::string frame_id = message.header.frame_id.empty() ? pose_reference_frame_ : message.header.frame_id;

    RCLCPP_INFO(get_logger(),
                "开始构建 MTC 任务：输入点=%zu，去重点后=%zu，参考坐标系=%s。输入 orientation 将被忽略。",
                message.poses.size(),
                physical_points.size(),
                frame_id.c_str());

    task_ = createTask(physical_points, frame_id);

    try {
      task_.init();
    } catch (mtc::InitStageException& exception) {
      RCLCPP_ERROR_STREAM(get_logger(), "MTC 任务初始化失败：\n" << exception);
      return;
    }

    const auto result = task_.plan(static_cast<std::size_t>(std::max(1, max_solutions_)));
    if (result != moveit::core::MoveItErrorCode::SUCCESS || task_.solutions().empty()) {
      std::ostringstream failure_stream;
      task_.explainFailure(failure_stream);
      RCLCPP_ERROR_STREAM(get_logger(), "MTC 任务规划失败：\n" << failure_stream.str());
      return;
    }

    // 这里把最优解发布给 introspection。
    // 这样 RViz 的 Motion Planning Tasks 面板就能看到任务步骤、候选和最终解。
    task_.introspection().publishSolution(*task_.solutions().front());

    RCLCPP_INFO(get_logger(),
                "MTC 任务规划成功：找到 %zu 个解（请求上限=%d），已发布最优解到 introspection。"
                "当前默认不自动执行，便于你在 RViz 里检查任务步骤。",
                task_.solutions().size(),
                max_solutions_);

    if (!auto_execute_) {
      return;
    }

    // 自动执行只是可选能力，默认关闭。
    // 这样可以兼容你后续想在 RViz 中手动查看和逐步处理任务的需求。
    const auto execute_result = task_.execute(*task_.solutions().front());
    if (execute_result != moveit::core::MoveItErrorCode::SUCCESS) {
      RCLCPP_ERROR(get_logger(), "MTC 任务执行失败，MoveItErrorCode=%d。", execute_result.val);
      return;
    }

    RCLCPP_INFO(get_logger(), "MTC 任务已自动执行完成。");
  }

  // 订阅回调本身只负责“接任务”和“启动后台线程”。
  // 这么做是为了避免在回调里长时间规划，导致同节点其他通信回调被饿死。
  void waypointsCallback(const geometry_msgs::msg::PoseArray::SharedPtr message)
  {
    bool expected = false;
    if (!task_running_.compare_exchange_strong(expected, true)) {
      RCLCPP_WARN(get_logger(), "当前已有 MTC 任务在规划中，忽略新收到的点列。");
      return;
    }

    std::thread([this, message_copy = *message]() mutable {
      planTaskForWaypoints(std::move(message_copy));
    }).detach();
  }

  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr waypoint_sub_;
  std::atomic_bool task_running_{ false };
  Task task_;

  std::string planning_group_;
  std::string end_effector_link_;
  std::string target_topic_;
  std::string pose_reference_frame_;

  int num_roll_samples_;
  int num_pitch_samples_;
  double pitch_range_degrees_;
  int max_solutions_;
  double stage_timeout_seconds_;
  bool enable_local_reseed_;
  int local_reseed_max_ik_solutions_;
  double local_reseed_min_solution_distance_;
  double cartesian_step_;
  double cartesian_min_fraction_;
  double max_velocity_scale_;
  double max_acceleration_scale_;
  std::vector<double> orientation_reference_axis_;
  std::vector<double> tool_rpy_offset_;
  bool auto_execute_;
  tf2::Quaternion tool_offset_;
};

int main(int argc, char** argv)
{
  // 标准 ROS 2 初始化。
  // 这里使用 automatically_declare_parameters_from_overrides，
  // 是为了让 launch 文件可以直接覆盖我们上面声明的参数。
  rclcpp::init(argc, argv);

  try {
    rclcpp::NodeOptions options;
    options.automatically_declare_parameters_from_overrides(true);

    auto node = std::make_shared<MtcLinearWaypointNode>(options);

    // MultiThreadedExecutor 的目的是让订阅、MTC introspection 和其他 ROS 通信
    // 在同一节点内尽量不要相互堵塞。
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();
  } catch (const std::exception& exception) {
    RCLCPP_FATAL(rclcpp::get_logger("mtc_linear_waypoint_node"), "节点启动失败：%s", exception.what());
    rclcpp::shutdown();
    return 1;
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("mtc_linear_waypoint_node"), "节点启动失败：未知异常");
    rclcpp::shutdown();
    return 1;
  }

  rclcpp::shutdown();
  return 0;
}