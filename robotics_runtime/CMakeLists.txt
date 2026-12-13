cmake_minimum_required(VERSION 3.22)
project(roboforge_runtime VERSION 0.1.0 LANGUAGES CXX)

option(ROBOFORGE_ROS "Build the ROS 2 action runtime" ON)
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime Linux C++ SDK")
find_path(ORT_INCLUDE onnxruntime_cxx_api.h HINTS "${ONNXRUNTIME_ROOT}/include" REQUIRED)
find_library(ORT_LIBRARY onnxruntime HINTS "${ONNXRUNTIME_ROOT}/lib" REQUIRED)

add_library(roboforge_policy SHARED src/policy.cpp src/c_api.cpp)
target_compile_features(roboforge_policy PUBLIC cxx_std_20)
target_compile_options(roboforge_policy PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(roboforge_policy PUBLIC include)
target_include_directories(roboforge_policy SYSTEM PRIVATE "${ORT_INCLUDE}")
target_link_libraries(roboforge_policy PUBLIC "${ORT_LIBRARY}")
get_filename_component(ORT_LIB_DIR "${ORT_LIBRARY}" DIRECTORY)
set_target_properties(roboforge_policy PROPERTIES INSTALL_RPATH "${ORT_LIB_DIR}")

include(CTest)
if(BUILD_TESTING)
  find_package(GTest REQUIRED)
  add_executable(test_policy test/test_policy.cpp)
  target_link_libraries(test_policy PRIVATE roboforge_policy GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(test_policy)
endif()

if(ROBOFORGE_ROS)
  enable_language(C)
  find_package(ament_cmake REQUIRED)
  find_package(rclcpp REQUIRED)
  find_package(rclcpp_action REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(geometry_msgs REQUIRED)
  find_package(std_msgs REQUIRED)
  find_package(rosidl_default_generators REQUIRED)
  rosidl_generate_interfaces(${PROJECT_NAME}
    "msg/Frame.msg"
    "msg/Feedback.msg"
    "msg/ServoCommand.msg"
    "action/RunPolicy.action"
    "srv/Prepare.srv"
    "srv/Score.srv"
    DEPENDENCIES std_msgs sensor_msgs geometry_msgs)
  add_executable(policy_node src/policy_node.cpp)
  target_link_libraries(policy_node roboforge_policy)
  ament_target_dependencies(policy_node rclcpp rclcpp_action std_msgs sensor_msgs geometry_msgs)
  rosidl_get_typesupport_target(typesupport ${PROJECT_NAME} rosidl_typesupport_cpp)
  target_link_libraries(policy_node "${typesupport}")
  set_target_properties(policy_node PROPERTIES INSTALL_RPATH "$ORIGIN/..;${ORT_LIB_DIR}")
  install(TARGETS roboforge_policy policy_node
    LIBRARY DESTINATION lib RUNTIME DESTINATION lib/${PROJECT_NAME})
  install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
  ament_export_dependencies(rosidl_default_runtime)
  ament_package()
endif()
