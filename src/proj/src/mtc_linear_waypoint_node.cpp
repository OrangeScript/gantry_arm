#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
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
#include <moveit/task_constructor/solvers/cartesian_path.h>
#include <moveit/task_constructor/solvers/pipeline_planner.h>
#include <moveit/task_constructor/stages/compute_ik.h>
#include <moveit/task_constructor/stages/connect.h>
#include <moveit/task_constructor/stages/current_state.h>
#include <moveit/task_constructor/stages/generate_pose.h>
#include <moveit/task_constructor/stages/move_relative.h>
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
constexpr double kEquivalentQuaternionDot = 1.0 - 1e-6;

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

double quaternionAbsDot(const geometry_msgs::msg::Quaternion& lhs, const geometry_msgs::msg::Quaternion& rhs)
{
  return std::abs(lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z + lhs.w * rhs.w);
}

void appendUniqueQuaternionCandidate(
  const geometry_msgs::msg::Quaternion& candidate,
  std::vector<geometry_msgs::msg::Quaternion>& candidates)
{
  const auto duplicate = std::find_if(
    candidates.begin(), candidates.end(),
    [&candidate](const geometry_msgs::msg::Quaternion& existing) {
      return quaternionAbsDot(existing, candidate) >= kEquivalentQuaternionDot;
    });

  if (duplicate == candidates.end()) {
    candidates.push_back(candidate);
  }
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
    max_solutions_ = getOrDeclareParameter<int>("max_solutions", 64);
    stage_timeout_seconds_ = getOrDeclareParameter<double>("stage_timeout_seconds", 10.0);
    task_timeout_seconds_ = getOrDeclareParameter<double>("task_timeout_seconds", 300.0);
    max_ik_solutions_per_pose_ = getOrDeclareParameter<int>("max_ik_solutions_per_pose", 4);
    ik_min_solution_distance_ = getOrDeclareParameter<double>("ik_min_solution_distance", 0.2);
    connect_max_distance_ = getOrDeclareParameter<double>("connect_max_distance", 0.01);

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
      "MTC 节点已启动：监听 %s，规划组=%s，末端链路=%s。",
      target_topic_.c_str(),
      planning_group_.c_str(),
      end_effector_link_.c_str());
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

  // 按“段”而不是单纯按“点”组织姿态候选。
  // 对于中间点，同时取前一段和后一段作为参考：
  // 1. 让该点的候选姿态既有利于从前一段收敛过来；
  // 2. 也有利于向后一段继续做 Cartesian Connect。
  std::vector<std::pair<geometry_msgs::msg::Point, geometry_msgs::msg::Point>> referenceSegmentsForPoint(
    std::size_t index,
    const std::vector<geometry_msgs::msg::Point>& points) const
  {
    std::vector<std::pair<geometry_msgs::msg::Point, geometry_msgs::msg::Point>> segments;
    segments.reserve(2);

    if (index > 0) {
      segments.emplace_back(points[index - 1], points[index]);
    }

    if (index + 1 < points.size()) {
      segments.emplace_back(points[index], points[index + 1]);
    }

    return segments;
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

  void appendOrientationSamples(
    const tf2::Quaternion& base_orientation,
    std::vector<geometry_msgs::msg::Quaternion>& candidates) const
  {
    const int roll_count = std::max(1, num_roll_samples_);
    const int pitch_count = std::max(1, num_pitch_samples_);
    const double pitch_range_rad = pitch_range_degrees_ * kPi / 180.0;

    for (int pitch_index = 0; pitch_index < pitch_count; ++pitch_index) {
      double pitch = 0.0;
      if (pitch_count > 1) {
        const double pitch_ratio = static_cast<double>(pitch_index) / static_cast<double>(pitch_count - 1);
        pitch = -pitch_range_rad + 2.0 * pitch_range_rad * pitch_ratio;
      }

      tf2::Quaternion local_pitch;
      local_pitch.setRPY(0.0, pitch, 0.0);
      local_pitch.normalize();

      for (int roll_index = 0; roll_index < roll_count; ++roll_index) {
        const double ratio = static_cast<double>(roll_index) / static_cast<double>(roll_count);
        const double roll = -kPi + 2.0 * kPi * ratio;

        tf2::Quaternion local_roll;
        local_roll.setRPY(roll, 0.0, 0.0);
        local_roll.normalize();

        tf2::Quaternion candidate = base_orientation * local_pitch * local_roll * tool_offset_;
        candidate.normalize();
        appendUniqueQuaternionCandidate(toQuaternionMsg(candidate), candidates);
      }
    }
  }

  // 对每个路径点，围绕与该点相邻的前后线段分别做姿态采样。
  // 中间点因此会同时获得“更适合进入该点”和“更适合离开该点”的候选，
  // 给 Connect 更多全局拼接的机会。
  std::vector<geometry_msgs::msg::Quaternion> sampleOrientationCandidates(
    std::size_t point_index,
    const std::vector<geometry_msgs::msg::Point>& points) const
  {
    const auto reference_segments = referenceSegmentsForPoint(point_index, points);

    std::vector<geometry_msgs::msg::Quaternion> candidates;
    candidates.reserve(static_cast<std::size_t>(
      std::max<std::size_t>(1, reference_segments.size()) *
      static_cast<std::size_t>(std::max(1, num_roll_samples_)) *
      static_cast<std::size_t>(std::max(1, num_pitch_samples_))));

    for (const auto& [from, to] : reference_segments) {
      appendOrientationSamples(buildBaseOrientation(from, to), candidates);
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
  // 第一个点不需要走直线，用 PipelinePlanner（默认 OMPL）做自由空间连接。
  // 这样从当前状态到首点时有更大的关节空间回旋余地。
  std::shared_ptr<mtc::solvers::PipelinePlanner> createFreePlanner() const
  {
    auto planner = std::make_shared<mtc::solvers::PipelinePlanner>(
      std::shared_ptr<rclcpp::Node>(const_cast<MtcLinearWaypointNode*>(this), [](rclcpp::Node*) {}));
    planner->setMaxVelocityScalingFactor(max_velocity_scale_);
    planner->setMaxAccelerationScalingFactor(max_acceleration_scale_);
    return planner;
  }

  // 每个点先展开成“若干目标位姿 × 每个位姿的多个 IK 状态”。
  // 这些状态还不代表已经连通，只是为后面的 Connect 提供更丰富的候选落点。
  std::unique_ptr<mtc::Alternatives> createPointStateAlternativesStage(
    std::size_t point_index,
    const std::vector<geometry_msgs::msg::Point>& points,
    const std::string& frame_id,
    mtc::Stage* monitored_stage) const
  {
    auto alternatives = std::make_unique<mtc::Alternatives>(
      "point_" + std::to_string(point_index) + "_state_candidates");

    const auto orientation_candidates = sampleOrientationCandidates(point_index, points);
    const auto& point = points[point_index];

    for (std::size_t candidate_index = 0; candidate_index < orientation_candidates.size(); ++candidate_index) {
      geometry_msgs::msg::PoseStamped target_pose;
      target_pose.header.frame_id = frame_id;
      target_pose.pose.position = point;
      target_pose.pose.orientation = orientation_candidates[candidate_index];

      auto generate_pose = std::make_unique<mtc::stages::GeneratePose>(
        "generate_point_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index));
      generate_pose->setMonitoredStage(monitored_stage);
      generate_pose->setPose(target_pose);
      generate_pose->properties().set("marker_ns", "mtc_waypoint_targets");

      auto compute_ik = std::make_unique<mtc::stages::ComputeIK>(
        "ik_point_" + std::to_string(point_index) + "_candidate_" + std::to_string(candidate_index));
      compute_ik->setGroup(planning_group_);
      compute_ik->setIKFrame(end_effector_link_);
      compute_ik->setTimeout(stage_timeout_seconds_);
      compute_ik->setMaxIKSolutions(static_cast<uint32_t>(std::max(1, max_ik_solutions_per_pose_)));
      compute_ik->setMinSolutionDistance(ik_min_solution_distance_);
      compute_ik->properties().configureInitFrom(mtc::Stage::INTERFACE, { "target_pose" });
      compute_ik->properties().set("marker_ns", "mtc_waypoint_path");
      compute_ik->insert(std::move(generate_pose));

      alternatives->add(std::move(compute_ik));
    }

    return alternatives;
  }

  template <typename PlannerT>
  std::unique_ptr<mtc::stages::Connect> createConnectStage(
    const std::string& stage_name,
    const std::shared_ptr<PlannerT>& planner) const
  {
    mtc::stages::Connect::GroupPlannerVector planners = {
      { planning_group_, std::static_pointer_cast<mtc::solvers::PlannerInterface>(planner) }
    };

    auto connect = std::make_unique<mtc::stages::Connect>(stage_name, planners);
    connect->setTimeout(stage_timeout_seconds_);
    connect->setMaxDistance(connect_max_distance_);
    connect->properties().set("merge_mode", mtc::stages::Connect::WAYPOINTS);
    connect->properties().set("marker_ns", "mtc_waypoint_path");
    return connect;
  }

  // 创建一个沿空间向量（from→to）做笛卡尔直线位移的 MoveRelative 阶段。
  // 与 Connect(CartesianPath) 的本质区别：
  //   MoveRelative 从上一阶段的真实关节状态出发，在关节连续性上天然兼容；
  //   Connect 需要在两个独立 IK 结果之间拼接，当两组解属于不同 IK 分支时笛卡尔
  //   路径无法连通，导致全部失败。
  std::unique_ptr<mtc::stages::MoveRelative> createCartesianSegmentStage(
    std::size_t point_index,
    const geometry_msgs::msg::Point& from,
    const geometry_msgs::msg::Point& to,
    const std::string& frame_id) const
  {
    auto move = std::make_unique<mtc::stages::MoveRelative>(
      "cartesian_segment_" + std::to_string(point_index - 1) + "_to_" + std::to_string(point_index),
      createCartesianPlanner());
    move->setGroup(planning_group_);
    move->setIKFrame(end_effector_link_);
    move->setTimeout(stage_timeout_seconds_);
    move->properties().set("marker_ns", "mtc_waypoint_path");

    geometry_msgs::msg::Vector3Stamped direction;
    direction.header.frame_id = frame_id;
    direction.vector.x = to.x - from.x;
    direction.vector.y = to.y - from.y;
    direction.vector.z = to.z - from.z;
    move->setDirection(direction);

    const double dist = std::sqrt(
      direction.vector.x * direction.vector.x +
      direction.vector.y * direction.vector.y +
      direction.vector.z * direction.vector.z);
    // 要求实际到达距离不低于目标距离的 min_fraction 倍，与 CartesianPath 设置一致。
    move->setMinDistance(dist * cartesian_min_fraction_);
    move->setMaxDistance(dist * 1.05);

    return move;
  }

  // 这个方法负责组装新的任务树：
  // 1. CurrentState 提供当前状态；
  // 2. 第一个点用 Connect(free_planner) + ComputeIK 做自由空间到达；
  // 3. 后续各段改用 MoveRelative(CartesianPath)，从上一真实关节状态沿位移向量
  //    直线运动，保持 IK 分支连续性，笛卡尔路径不会断。
  Task createTask(const std::vector<geometry_msgs::msg::Point>& points, const std::string& frame_id) const
  {
    Task task;
    task.setName("linear waypoint mtc task");
    task.loadRobotModel(std::shared_ptr<rclcpp::Node>(const_cast<MtcLinearWaypointNode*>(this), [](rclcpp::Node*) {}));

    task.setProperty("group", planning_group_);
    task.setProperty("ik_frame", end_effector_link_);
    task.enableIntrospection(true);
    task.setTimeout(task_timeout_seconds_ > 0.0 ? task_timeout_seconds_ : std::numeric_limits<double>::max());

    auto current_state = std::make_unique<mtc::stages::CurrentState>("current_state");
    auto* current_state_ptr = current_state.get();
    task.add(std::move(current_state));

    const auto free_planner = createFreePlanner();

    // ── 第一个点：自由空间 Connect + IK ──────────────────────────────
    task.add(createConnectStage("connect_start_to_point_0", free_planner));
    task.add(createPointStateAlternativesStage(0, points, frame_id, current_state_ptr));

    // ── 后续各点：直接用 MoveRelative 沿向量直线移动 ────────────────
    // 每段起点是上一段结束后的真实关节状态，IK 分支天然连续，笛卡尔路径不会断。
    for (std::size_t i = 1; i < points.size(); ++i) {
      task.add(createCartesianSegmentStage(i, points[i - 1], points[i], frame_id));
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
                "开始构建 MTC 任务：输入点=%zu，去重点后=%zu，参考坐标系=%s。"
                "搜索策略=Connect 段级连接，输入 orientation 将被忽略。",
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

    const std::size_t requested_solutions =
      max_solutions_ > 0 ? static_cast<std::size_t>(max_solutions_) : 0;

    const auto result = task_.plan(requested_solutions);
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
                "MTC 任务规划成功：找到 %zu 个解，已发布最优解到 introspection。"
                "max_solutions=%d，task_timeout=%.1f 秒。当前默认不自动执行。",
                task_.solutions().size(),
                max_solutions_,
                task_timeout_seconds_);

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
  double task_timeout_seconds_;
  double cartesian_step_;
  double cartesian_min_fraction_;
  double max_velocity_scale_;
  double max_acceleration_scale_;
  int max_ik_solutions_per_pose_;
  double ik_min_solution_distance_;
  double connect_max_distance_;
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