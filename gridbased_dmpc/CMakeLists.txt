cmake_minimum_required(VERSION 3.8)
project(gridbased_dmpc)

# Default to C99
if(NOT CMAKE_C_STANDARD)
  set(CMAKE_C_STANDARD 99)
endif()

# Default to C++14
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Trova i pacchetti necessari
find_package(ament_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)
#find_package(geometry_msgs REQUIRED)
#find_package(nav_msgs REQUIRED)
#find_package(std_msgs REQUIRED)
#find_package(sensor_msgs REQUIRED)
#find_package(action_msgs REQUIRED)
#find_package(visualization_msgs REQUIRED)

# Generazione di messaggi, servizi e azioni
rosidl_generate_interfaces(${PROJECT_NAME}
#  msg/Edge.msg
#  msg/OSCS.msg
#  msg/QEllipse.msg
#  srv/EdgesList.srv
#  srv/OSCSList.srv
  "action/AngleTargetPoint.action"
  "action/OSCSTarget.action"
  DEPENDENCIES action_msgs builtin_interfaces std_msgs geometry_msgs
)

# Installazione degli script Python
#install(
#  DIRECTORY scripts/
#  DESTINATION lib/${PROJECT_NAME}
#)

# Installazione dei modelli Gazebo
#install(
#  DIRECTORY models/
#  DESTINATION share/${PROJECT_NAME}/models
#  USE_SOURCE_PERMISSIONS
#)

# Installazione dei file di configurazione Gazebo
#install(
#  DIRECTORY worlds/
#  DESTINATION share/${PROJECT_NAME}/worlds
#  USE_SOURCE_PERMISSIONS
#)

# Installazione dei file di lancio
#install(
#  DIRECTORY launch/
#  DESTINATION share/${PROJECT_NAME}/launch
#)

ament_python_install_package(${PROJECT_NAME})
install(DIRECTORY action DESTINATION share/${PROJECT_NAME})


install(DIRECTORY launch models params rviz urdf worlds
  DESTINATION share/${PROJECT_NAME}/
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

# Abilita la generazione dei messaggi e servizi durante la build
ament_export_dependencies(rosidl_default_runtime)

ament_package()
