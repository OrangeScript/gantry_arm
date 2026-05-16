#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <tf2/LinearMath/Quaternion.hpp>

#include <cmath>
using namespace std::chrono_literals;

class WaypointPublisher: public rclcpp::Node
{
public:
    WaypointPublisher(): Node("WaypointPublisher"),click_count_(0)
    {
        this->declare_parameter<int>("target_point_count",4);
        this->get_parameter("target_point_count",target_count_);

        rviz_point_sub_ = this->create_subscription<geometry_msgs::msg::PointStamped>
        ("/clicked_point",10,std::bind(&WaypointPublisher::rvizPointCallback,this,std::placeholders::_1));

        task_pub_ = this->create_publisher<geometry_msgs::msg::PoseArray>("/task_waypoints",10);

        RCLCPP_INFO(this->get_logger(),"当前收集到%d个点后执行",target_count_);
    }

private:
    int click_count_;
    void rvizPointCallback(const geometry_msgs::msg::PointStamped::SharedPtr msg)
    {
        click_count_++;
        RCLCPP_INFO(this->get_logger(),"收到第 %zu 个点: [X: %.3f, Y: %.3f, Z: %.3f]",
                    collected_points_.size() + 1, msg->point.x,msg->point.y,msg->point.z);
        geometry_msgs::msg::Pose pose;

        pose.position.x = msg->point.x;
        pose.position.y = msg->point.y;
        pose.position.z = msg->point.z;

        if(collected_points_.empty())
        {
            pose.orientation.w = 1.0;
            collected_points_.push_back(pose);
        }
        else
        {
            // 获取上一次最终到达的位姿
            geometry_msgs::msg::Pose prev_pose = collected_points_.back();

            // 1. 计算从上一个点到这一个点的方向角 (计算 XY 平面上的偏航角 Yaw)
            double dx = pose.position.x - prev_pose.position.x;
            double dy = pose.position.y - prev_pose.position.y;
            double dz = pose.position.z - prev_pose.position.z;
            double yaw = std::atan2(dy, dx); // 反正切求出朝向角度
            double xy_dist = std::sqrt(dx * dx + dy * dy);

        // 4. 计算俯仰角 Pitch (上下抬头/低头)
        // 提示：在 ROS 标准右手坐标系中(X向前, Y向左, Z向上)，目标在上方(dz>0)时，
        // 需要绕 Y 轴做负向旋转才能让 X 轴抬起来，所以这里是 -dz
            double pitch = std::atan2(-dz, xy_dist);

        // 5. 翻滚角 Roll 通常保持为 0，除非你需要它“歪着脑袋”走
            double roll = 0.0;
            // 2. 将欧拉角 (Roll=0, Pitch=0, Yaw) 转换为四元数
            tf2::Quaternion q;
            q.setRPY(roll, pitch, yaw);

            // 3. 构造【原地转向点】：位置还是上一个点，但姿态变成了对准新点
            geometry_msgs::msg::Pose turn_pose;
            turn_pose.position = prev_pose.position; 
            turn_pose.orientation.x = q.x();
            turn_pose.orientation.y = q.y();
            turn_pose.orientation.z = q.z();
            turn_pose.orientation.w = q.w();

            // 4. 构造【直线移动点】：位置是新点，姿态保持对准的方向
            pose.orientation = turn_pose.orientation;

            // 5. 按顺序将这两个动作压入队列
            collected_points_.push_back(turn_pose);
            collected_points_.push_back(pose);
        }

        if(click_count_ >= target_count_)
        {
            RCLCPP_INFO(this->get_logger(), "已收集 %d 个物理点 (生成了 %zu 个动作序列)！正在发送...", 
                        target_count_, collected_points_.size());
            
            publishTaskQueue(msg->header.frame_id);
            
            // 清理缓存，准备下一轮
            collected_points_.clear();
            click_count_ = 0; 
            RCLCPP_INFO(this->get_logger(), "====== 缓存已清空。您可以开始新一轮的选点。 ======");
        }
    }

    void publishTaskQueue(const std::string& frame_id)
    {
        geometry_msgs::msg::PoseArray waypoints_msg;
        waypoints_msg.header.stamp = this->now();
        waypoints_msg.header.frame_id = frame_id;
        waypoints_msg.poses = collected_points_;
        task_pub_->publish(waypoints_msg);
    }


    rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr rviz_point_sub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr task_pub_;
    std::vector<geometry_msgs::msg::Pose> collected_points_;
    size_t target_count_;
};


int main(int argc,char** argv)
{
    rclcpp::init(argc,argv);
    rclcpp::spin(std::make_shared<WaypointPublisher>());
    rclcpp::shutdown();
    return 0;
}
