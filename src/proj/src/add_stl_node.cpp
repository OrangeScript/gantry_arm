#include <rclcpp/rclcpp.hpp>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit_msgs/msg/collision_object.hpp>
#include <geometric_shapes/shape_operations.h> // 用于读取 STL
#include <geometric_shapes/shapes.h>
#include <shape_msgs/msg/mesh.hpp>

int main(int argc, char** argv)
{
    // 1. 初始化 ROS 2
    rclcpp::init(argc, argv);
    
    // 创建节点 (使用 NodeOptions 允许声明参数等)
    rclcpp::NodeOptions node_options;
    node_options.automatically_declare_parameters_from_overrides(true);
    auto node = rclcpp::Node::make_shared("add_stl_collision_node", node_options);

    // MoveIt 2 的很多 API 需要后台有线程在跑才能正常通信，所以我们开一个独立线程来 spin
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    std::thread spinner = std::thread([&executor]() { executor.spin(); });

    // 2. 实例化 PlanningSceneInterface
    moveit::planning_interface::PlanningSceneInterface planning_scene_interface;

    // 3. 定义碰撞体基本属性
    moveit_msgs::msg::CollisionObject collision_object;
    collision_object.id = "workpiece_stl"; // 碰撞体的名字
    
    // 使用 MoveIt planning scene 一定认识的模型根坐标系。SRDF 里的 world 是 virtual_joint 父 frame，
    // 但某些本地 PlanningScene 不会把它作为可直接添加碰撞物体的 frame。
    collision_object.header.frame_id = "base_link";

    RCLCPP_INFO(node->get_logger(), "正在读取 STL 文件...");

    // 4. 读取 STL 文件并转换为 ROS Mesh 消息
    // 【关键】修改为你的 STL 文件的实际路径，推荐使用 package:// 相对路径
    std::string stl_path = "package://proj/meshes/workpiece.STL";
    
    Eigen::Vector3d scale(1, 1, 1); // 缩放比例，如果你的 STL 是毫米单位，这里可能需要改成 (0.001, 0.001, 0.001)
    shapes::Mesh* m = shapes::createMeshFromResource(stl_path, scale);
    
    if (m == nullptr) {
        RCLCPP_ERROR(node->get_logger(), "读取 STL 文件失败，请检查路径: %s", stl_path.c_str());
        rclcpp::shutdown();
        return -1;
    }

    shape_msgs::msg::Mesh mesh_msg;
    shapes::ShapeMsg shape_msg;
    shapes::constructMsgFromShape(m, shape_msg);
    mesh_msg = boost::get<shape_msgs::msg::Mesh>(shape_msg);

    // 5. 设置 STL 在场景中的位置和姿态
    geometry_msgs::msg::Pose mesh_pose;
    mesh_pose.orientation.w = 1.0; 
    mesh_pose.position.x = 0; // X轴方向偏置 (米)
    mesh_pose.position.y = 0.5; // Y轴方向偏置
    mesh_pose.position.z = 0; // Z轴方向偏置

    // 6. 将 Mesh 添加到碰撞体对象中
    collision_object.meshes.push_back(mesh_msg);
    collision_object.mesh_poses.push_back(mesh_pose);
    collision_object.operation = collision_object.ADD;

    // 7. 发布到 MoveIt 规划场景中
    RCLCPP_INFO(node->get_logger(), "正在将碰撞体加入场景...");
    planning_scene_interface.applyCollisionObject(collision_object);

    // 稍微等待一下，确保消息发送成功并在 RViz 中渲染出来
    rclcpp::sleep_for(std::chrono::seconds(1));
    RCLCPP_INFO(node->get_logger(), "====== 碰撞体已成功加入！======");

    // 清理资源并退出
    delete m;
    rclcpp::shutdown();
    spinner.join();
    
    return 0;
}
