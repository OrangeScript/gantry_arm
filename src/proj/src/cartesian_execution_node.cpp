#include <rclcpp/rclcpp.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <moveit_visual_tools/moveit_visual_tools.h> // [新增] 引入可视化工具头文件
#include <cmath>
#include <limits>
#include <optional>

namespace
{
constexpr double kApproachPlanningTime = 15.0;
constexpr int kPlanningAttemptsPerRequest = 10;
constexpr int kExactIkRounds = 6;
constexpr int kApproxIkRounds = 4;
constexpr int kPoseTargetRounds = 3;
constexpr double kStrictPositionTolerance = 0.002;
constexpr double kStrictOrientationTolerance = 0.01;
constexpr double kRelaxedPositionTolerance = 0.005;
constexpr double kRelaxedOrientationTolerance = 0.03;

template <typename T>
T getOrDeclareParameter(const rclcpp::Node::SharedPtr& node, const std::string& name, const T& default_value)
{
    if (node->has_parameter(name)) {
        return node->get_parameter(name).get_value<T>();
    }

    return node->declare_parameter<T>(name, default_value);
}
}  // namespace

static const rclcpp::Logger LOGGER = rclcpp::get_logger("cartesian_executor");

class CartesianExecutor : public rclcpp::Node
{
public:
    using Plan = moveit::planning_interface::MoveGroupInterface::Plan;

    CartesianExecutor(const rclcpp::NodeOptions& options)
        : Node("cartesian_executor", options)
    {
        // 1. 初始化订阅器，监听上游发送的路点数组
        waypoints_sub_ = this->create_subscription<geometry_msgs::msg::PoseArray>(
            "/task_waypoints", 10,
            std::bind(&CartesianExecutor::waypointsCallback, this, std::placeholders::_1));

        RCLCPP_INFO(LOGGER, "执行器节点已启动！正在监听 /task_waypoints 话题...");
    }

    // 必须要有一个方法来延迟初始化 MoveGroupInterface 和 VisualTools
    void setMoveGroup(std::shared_ptr<moveit::planning_interface::MoveGroupInterface> mg,
                      const std::string& requested_end_effector_link) {
        move_group_ = mg;
        end_effector_link_ = resolveEndEffectorLink(requested_end_effector_link);

        move_group_->setPlanningTime(kApproachPlanningTime);
        move_group_->setNumPlanningAttempts(kPlanningAttemptsPerRequest);
        move_group_->setGoalPositionTolerance(kStrictPositionTolerance);
        move_group_->setGoalOrientationTolerance(kStrictOrientationTolerance);
        move_group_->setPoseReferenceFrame(move_group_->getPlanningFrame());

        // [新增] 初始化可视化工具
        // 注意：必须在这里初始化，因为我们需要使用 move_group_->getRobotModel()
        visual_tools_ = std::make_shared<moveit_visual_tools::MoveItVisualTools>(
            std::shared_ptr<rclcpp::Node>(this, [](rclcpp::Node*){}), // 传递当前节点的共享指针
            move_group_->getPlanningFrame(),
            "cartesian_executor_rviz",
            move_group_->getRobotModel());
            
        visual_tools_->deleteAllMarkers();
        visual_tools_->loadRemoteControl();

        RCLCPP_INFO(LOGGER,
                    "MoveGroup 已初始化: group=%s, planning_frame=%s, pose_reference_frame=%s, end_effector_link=%s",
                    move_group_->getName().c_str(),
                    move_group_->getPlanningFrame().c_str(),
                    move_group_->getPoseReferenceFrame().c_str(),
                    end_effector_link_.c_str());
    }

private:
    std::string resolveEndEffectorLink(const std::string& requested_end_effector_link)
    {
        const auto robot_model = move_group_->getRobotModel();
        const auto* joint_model_group = robot_model->getJointModelGroup(move_group_->getName());
        if (!joint_model_group) {
            throw std::runtime_error("规划组不存在: " + move_group_->getName());
        }

        if (!requested_end_effector_link.empty()) {
            if (joint_model_group->hasLinkModel(requested_end_effector_link) &&
                move_group_->setEndEffectorLink(requested_end_effector_link)) {
                RCLCPP_INFO(LOGGER, "使用请求的末端链路: %s", requested_end_effector_link.c_str());
                return requested_end_effector_link;
            }

            RCLCPP_WARN(LOGGER, "请求的末端链路 %s 不属于规划组 %s，尝试自动回退。",
                        requested_end_effector_link.c_str(), move_group_->getName().c_str());
        }

        const auto configured_link = move_group_->getEndEffectorLink();
        if (!configured_link.empty() && joint_model_group->hasLinkModel(configured_link)) {
            return configured_link;
        }

        const auto& link_names = joint_model_group->getLinkModelNames();
        if (link_names.empty()) {
            throw std::runtime_error("规划组没有可用 link: " + move_group_->getName());
        }

        const std::string fallback_link = link_names.back();
        move_group_->setEndEffectorLink(fallback_link);
        RCLCPP_WARN(LOGGER, "自动回退到规划组末端链路: %s", fallback_link.c_str());
        return fallback_link;
    }

    geometry_msgs::msg::PoseStamped makeTargetPose(const geometry_msgs::msg::Pose& target_pose,
                                                   const std::string& frame_id) const
    {
        geometry_msgs::msg::PoseStamped stamped_pose;
        stamped_pose.header.frame_id = frame_id.empty() ? move_group_->getPoseReferenceFrame() : frame_id;
        stamped_pose.pose = target_pose;
        return stamped_pose;
    }

    double computeDistanceFromFrameOrigin(const geometry_msgs::msg::Pose& pose) const
    {
        return std::sqrt((pose.position.x * pose.position.x) +
                         (pose.position.y * pose.position.y) +
                         (pose.position.z * pose.position.z));
    }

    double computePlanCost(const Plan& plan) const
    {
        const auto& points = plan.trajectory.joint_trajectory.points;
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

        const auto& total_duration = points.back().time_from_start;
        const double total_time = static_cast<double>(total_duration.sec) +
                                  static_cast<double>(total_duration.nanosec) * 1e-9;
        return joint_motion + total_time;
    }

    bool setTargetForPlanning(const geometry_msgs::msg::PoseStamped& target_pose, bool approximate_ik,
                              bool use_pose_target)
    {
        move_group_->clearPoseTargets();
        move_group_->clearPathConstraints();
        move_group_->setStartStateToCurrentState();

        if (use_pose_target) {
            return move_group_->setPoseTarget(target_pose, end_effector_link_);
        }

        if (approximate_ik) {
            return move_group_->setApproximateJointValueTarget(target_pose, end_effector_link_);
        }

        return move_group_->setJointValueTarget(target_pose, end_effector_link_);
    }

    void tryPlanningRounds(const geometry_msgs::msg::PoseStamped& target_pose, const std::string& strategy_name,
                           bool approximate_ik, bool use_pose_target, int rounds, double position_tolerance,
                           double orientation_tolerance, std::optional<Plan>& best_plan, double& best_cost)
    {
        move_group_->setPlanningTime(kApproachPlanningTime);
        move_group_->setNumPlanningAttempts(kPlanningAttemptsPerRequest);
        move_group_->setGoalPositionTolerance(position_tolerance);
        move_group_->setGoalOrientationTolerance(orientation_tolerance);

        for (int round = 1; round <= rounds; ++round) {
            if (!setTargetForPlanning(target_pose, approximate_ik, use_pose_target)) {
                RCLCPP_WARN(LOGGER, "%s: 第 %d 次未能设置目标，跳过。", strategy_name.c_str(), round);
                continue;
            }

            Plan candidate_plan;
            const auto result = move_group_->plan(candidate_plan);
            if (result != moveit::core::MoveItErrorCode::SUCCESS ||
                candidate_plan.trajectory.joint_trajectory.points.empty()) {
                RCLCPP_WARN(LOGGER, "%s: 第 %d 次规划失败。", strategy_name.c_str(), round);
                continue;
            }

            const double candidate_cost = computePlanCost(candidate_plan);
            const auto& duration = candidate_plan.trajectory.joint_trajectory.points.back().time_from_start;
            const double total_time = static_cast<double>(duration.sec) + static_cast<double>(duration.nanosec) * 1e-9;
            RCLCPP_INFO(LOGGER,
                        "%s: 第 %d 次规划成功，轨迹点数=%zu，耗时=%.3fs，代价=%.4f。",
                        strategy_name.c_str(), round,
                        candidate_plan.trajectory.joint_trajectory.points.size(),
                        total_time,
                        candidate_cost);

            if (!best_plan || candidate_cost < best_cost) {
                best_plan = candidate_plan;
                best_cost = candidate_cost;
            }
        }
    }

    std::optional<Plan> planBestApproach(const geometry_msgs::msg::PoseStamped& target_pose)
    {
        std::optional<Plan> best_plan;
        double best_cost = std::numeric_limits<double>::infinity();

        RCLCPP_INFO(LOGGER,
                    "开始稳健起始点规划：每次请求内部尝试 %d 次，并在多轮结果中选择最优轨迹。",
                    kPlanningAttemptsPerRequest);

        tryPlanningRounds(target_pose, "精确IK关节目标", false, false, kExactIkRounds,
                          kStrictPositionTolerance, kStrictOrientationTolerance, best_plan, best_cost);

        if (!best_plan) {
            RCLCPP_WARN(LOGGER, "精确IK关节目标未成功，切换到近似IK关节目标。");
            tryPlanningRounds(target_pose, "近似IK关节目标", true, false, kApproxIkRounds,
                              kRelaxedPositionTolerance, kRelaxedOrientationTolerance, best_plan, best_cost);
        }

        if (!best_plan) {
            RCLCPP_WARN(LOGGER, "近似IK关节目标未成功，最后尝试末端位姿目标规划。");
            tryPlanningRounds(target_pose, "末端位姿目标", false, true, kPoseTargetRounds,
                              kRelaxedPositionTolerance, kRelaxedOrientationTolerance, best_plan, best_cost);
        }

        move_group_->clearPoseTargets();
        return best_plan;
    }

    void waypointsCallback(const geometry_msgs::msg::PoseArray::SharedPtr msg)
    {
        if (!move_group_ || !visual_tools_) {
            RCLCPP_ERROR(LOGGER, "MoveGroup 或 VisualTools 尚未初始化！");
            return;
        }

        if (msg->poses.empty()) {
            RCLCPP_WARN(LOGGER, "收到的路点数组为空，忽略此次任务。");
            return;
        }

        RCLCPP_INFO(LOGGER, "====== 收到新任务！共 %zu 个路点 ======", msg->poses.size());
        const std::string target_frame = msg->header.frame_id.empty() ? move_group_->getPoseReferenceFrame()
                                                                      : msg->header.frame_id;
        move_group_->setPoseReferenceFrame(target_frame);
        RCLCPP_INFO(LOGGER,
                    "任务配置: planning_group=%s, end_effector_link=%s, planning_frame=%s, target_frame=%s, 首点距离目标坐标原点=%.3fm",
                    move_group_->getName().c_str(),
                    end_effector_link_.c_str(),
                    move_group_->getPlanningFrame().c_str(),
                    target_frame.c_str(),
                    computeDistanceFromFrameOrigin(msg->poses.front()));
        if (computeDistanceFromFrameOrigin(msg->poses.front()) > 5.0) {
            RCLCPP_WARN(LOGGER,
                        "首个目标点距离 %s 原点超过 5m。若这是米单位，通常已远超机械臂工作空间，IK 和采样规划大概率都会失败。",
                        target_frame.c_str());
        }

        // 2. 将 PoseArray 转换为 std::vector<Pose>
        std::vector<geometry_msgs::msg::Pose> waypoints;
        for (const auto& pose : msg->poses) {
            waypoints.push_back(pose);
        }
        const auto target_pose = makeTargetPose(waypoints.front(), target_frame);

        // 3. 第一步：先移动到轨迹的第一个起始点 (普通的关节空间规划)
        RCLCPP_INFO(LOGGER, "正在移动到轨迹起始点...");
        const auto approach_plan = planBestApproach(target_pose);
        if (approach_plan) {
            if (move_group_->execute(*approach_plan) != moveit::core::MoveItErrorCode::SUCCESS) {
                RCLCPP_ERROR(LOGGER, "起始点轨迹执行失败，任务中止！");
                return;
            }
            move_group_->stop();
            RCLCPP_INFO(LOGGER, "成功到达起始点！");
        } else {
            RCLCPP_ERROR(LOGGER, "所有起始点规划策略均失败，任务中止！");
            return;
        }

        // 4. 第二步：计算 Cartesian (笛卡尔) 描边路径
        moveit_msgs::msg::RobotTrajectory trajectory;
        const double eef_step = 0.005; // 5毫米解析度
        move_group_->setStartStateToCurrentState();
        
        RCLCPP_INFO(LOGGER, "正在计算笛卡尔直线轨迹...");
        double fraction = move_group_->computeCartesianPath(waypoints, eef_step, trajectory);
        RCLCPP_INFO(LOGGER, "笛卡尔路径计算完成，覆盖率: %.2f%%", fraction * 100.0);

        // [新增] 将生成的路径和目标路点画在 RViz 中
        visual_tools_->deleteAllMarkers();
        namespace rvt = rviz_visual_tools;
        // 画出目标路点连线 (绿色)
        visual_tools_->publishPath(waypoints, rvt::LIME_GREEN, rvt::SMALL);
        // 画出实际求解出的 TCP 运动轨迹
        const moveit::core::JointModelGroup* joint_model_group =
            move_group_->getCurrentState()->getJointModelGroup(move_group_->getName());
        visual_tools_->publishTrajectoryLine(trajectory, joint_model_group);
        // 触发 RViz 渲染
        visual_tools_->trigger();

        // 5. 第三步：执行轨迹
        if (fraction > 0.9) {
            RCLCPP_INFO(LOGGER, "路径合法，开始执行加工！");
            move_group_->execute(trajectory);
            RCLCPP_INFO(LOGGER, "====== 任务执行完毕 ======");
        } else {
            RCLCPP_ERROR(LOGGER, "路径覆盖率不足 (%.2f%%)，可能存在奇异点或超出臂展，取消执行。", fraction * 100.0);
        }
    }

    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr waypoints_sub_;
    std::shared_ptr<moveit::planning_interface::MoveGroupInterface> move_group_;
    std::shared_ptr<moveit_visual_tools::MoveItVisualTools> visual_tools_; // [新增]
    std::string end_effector_link_;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::NodeOptions node_options;
    node_options.automatically_declare_parameters_from_overrides(true);

    // 创建执行器节点
    auto executor_node = std::make_shared<CartesianExecutor>(node_options);

    // 在 ROS 2 中，带有 MoveGroup 的节点最好使用多线程执行器，防止死锁
    rclcpp::executors::MultiThreadedExecutor ros_executor;
    ros_executor.add_node(executor_node);

    // 在后台线程启动 spin
    std::thread spin_thread([&ros_executor]() { ros_executor.spin(); });

    // 初始化 MoveGroupInterface
    const std::string planning_group = getOrDeclareParameter<std::string>(executor_node, "planning_group", "whole");
    const std::string requested_end_effector_link =
        getOrDeclareParameter<std::string>(executor_node, "end_effector_link", "");
    auto move_group = std::make_shared<moveit::planning_interface::MoveGroupInterface>(executor_node, planning_group);

    // 将 MoveGroup 传递给节点
    executor_node->setMoveGroup(move_group, requested_end_effector_link);

    // 阻塞主线程，保持节点存活
    spin_thread.join();
    rclcpp::shutdown();
    return 0;
}