cmake_minimum_required(VERSION 3.8)
project(gantry_arm)

# 1. 寻找 ROS 2 的构建系统 ament_cmake (替代 catkin)
find_package(ament_cmake REQUIRED)

# （可选）如果你有其他依赖项，比如 rclcpp，可以加在这里：
# find_package(rclcpp REQUIRED)

# 2. 安装目录：ROS 2 使用 share/${PROJECT_NAME} 作为共享文件的默认安装路径
# 这里直接将 config, launch, meshes, urdf 文件夹安装到正确位置，无需使用 foreach 循环
install(DIRECTORY config launch meshes urdf
  DESTINATION share/${PROJECT_NAME}
)

# 3. 声明这是一个 ament 软件包 (替代 catkin_package())
ament_package()