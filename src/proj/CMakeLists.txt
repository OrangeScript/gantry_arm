cmake_minimum_required(VERSION 3.8)
project(proj)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(moveit_core REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(moveit_visual_tools REQUIRED)
find_package(moveit_task_constructor_core REQUIRED)
find_package(geometric_shapes REQUIRED)
find_package(shape_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(proj_interfaces REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(descartes_light QUIET COMPONENTS core)

add_library(weld_strategy_planner_core
  src/weld_strategy_planner.cpp
  src/weld_pose_sampler.cpp
  src/ik_candidate_generator.cpp
  src/layered_graph_planner.cpp
  src/trajectory_assembler.cpp
)
target_include_directories(weld_strategy_planner_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(
  weld_strategy_planner_core
  geometry_msgs
  moveit_core
  moveit_msgs
  moveit_ros_planning_interface
)
if(descartes_light_FOUND)
  target_compile_definitions(weld_strategy_planner_core PRIVATE PROJ_HAS_DESCARTES_LIGHT=1)
  target_link_libraries(weld_strategy_planner_core descartes::descartes_light)
else()
  target_compile_definitions(weld_strategy_planner_core PRIVATE PROJ_HAS_DESCARTES_LIGHT=0)
endif()

add_executable(add_stl_node src/add_stl_node.cpp)
add_executable(waypoint_pub_node src/waypoint_pub_node.cpp)
add_executable(mtc_linear_waypoint_node src/mtc_linear_waypoint_node.cpp)
add_executable(hybrid_waypoint_executor_node src/hybrid_waypoint_executor_node.cpp)
add_executable(orientation_space_sampler_node src/orientation_space_sampler_node.cpp)
add_executable(hybrid_weld_task_server_node src/hybrid_weld_task_server_node.cpp)
add_executable(weld_strategy_planner_node src/weld_strategy_planner_node.cpp)
target_include_directories(weld_strategy_planner_node PRIVATE include)
target_link_libraries(weld_strategy_planner_node weld_strategy_planner_core)

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/test_planner.cpp)
  add_executable(test_planner src/test_planner.cpp)
  ament_target_dependencies(
    test_planner
    rclcpp
    geometry_msgs
    moveit_ros_planning_interface
  )
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/cartesian_execution_node.cpp)
  add_executable(cartesian_node src/cartesian_execution_node.cpp)
  ament_target_dependencies(
    cartesian_node
    moveit_ros_planning_interface
    rclcpp
    moveit_msgs
    moveit_visual_tools
  )
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/chomp_global_waypoint_node.cpp)
  add_executable(chomp_global_waypoint_node src/chomp_global_waypoint_node.cpp)
  ament_target_dependencies(
    chomp_global_waypoint_node
    rclcpp
    geometry_msgs
    moveit_ros_planning_interface
    moveit_msgs
    sensor_msgs
    tf2
  )
endif()
# 链接库
ament_target_dependencies(add_stl_node
  rclcpp
  moveit_ros_planning_interface
  geometric_shapes
  shape_msgs
)
ament_target_dependencies(waypoint_pub_node 
  rclcpp 
  geometry_msgs
  tf2           # <--- 加上这个
)
ament_target_dependencies(
  mtc_linear_waypoint_node
  rclcpp
  geometry_msgs
  moveit_msgs
  moveit_task_constructor_core
  tf2
)
ament_target_dependencies(
  hybrid_waypoint_executor_node
  rclcpp
  geometry_msgs
  moveit_msgs
  moveit_ros_planning_interface
  moveit_task_constructor_core
  visualization_msgs
  tf2
)
ament_target_dependencies(
  orientation_space_sampler_node
  rclcpp
  geometry_msgs
  moveit_ros_planning_interface
  tf2
  tf2_ros
  tf2_geometry_msgs
  visualization_msgs
)
ament_target_dependencies(
  hybrid_weld_task_server_node
  rclcpp
  rclcpp_action
  geometry_msgs
  moveit_core
  moveit_msgs
  moveit_ros_planning_interface
  proj_interfaces
  tf2
  tf2_ros
  tf2_geometry_msgs
  visualization_msgs
)
ament_target_dependencies(
  weld_strategy_planner_node
  rclcpp
  rclcpp_action
  geometry_msgs
  moveit_core
  moveit_msgs
  moveit_ros_planning_interface
  proj_interfaces
  tf2
  tf2_ros
  tf2_geometry_msgs
  visualization_msgs
)

install(DIRECTORY meshes DESTINATION share/${PROJECT_NAME})
install(DIRECTORY include/
  DESTINATION include
)
install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)
install(TARGETS weld_strategy_planner_core
  EXPORT export_weld_strategy_planner_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS
  add_stl_node
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS
  waypoint_pub_node
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS
  mtc_linear_waypoint_node
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS
  hybrid_waypoint_executor_node
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS
  orientation_space_sampler_node
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS
  hybrid_weld_task_server_node
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS
  weld_strategy_planner_node
  DESTINATION lib/${PROJECT_NAME}
)

if(TARGET test_planner)
  install(TARGETS
    test_planner
    DESTINATION lib/${PROJECT_NAME}
  )
endif()

if(TARGET chomp_global_waypoint_node)
  install(TARGETS
    chomp_global_waypoint_node
    DESTINATION lib/${PROJECT_NAME}
  )
endif()

if(TARGET cartesian_node)
  install(TARGETS cartesian_node
    DESTINATION lib/${PROJECT_NAME})
endif()
install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)
ament_export_include_directories(include)
ament_export_targets(export_weld_strategy_planner_core HAS_LIBRARY_TARGET)
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
