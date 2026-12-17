"""Industrial environment in Gazebo Harmonic with a fleet of TurtleBot3 controlled by the grid-based DMPC."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, GroupAction,
                            IncludeLaunchDescription, OpaqueFunction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace

ARGUMENTS = {
    'gui': 'true',
    'rviz': 'true',
    'model': 'waffle',
    'number_tb3s': '3',
    'Ts_robot': '0.5',  # Sampling time
    'lidar_update_rate': '2',  # Ts^-1
    'v_max': '0.26',  # Maximum linear velocity
    'w_max': '1.82',  # Maximum angular velocity
    'inflate_radius': '0.1',  # R_F
    'map_resolution': '0.05',  # Delta r
    'increment': '12',  # R / (Delta r)
    'min_distance': '0.01',
    'fq_update_global_path': '0.5',  # f_{GP}
    'fs_scheduler': '0.5',  # f_{Sc}
}

# initial poses of the robots, as in the ROS 1 package
POSES = [(0.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 2.0, 0.0, 0.0)]


def launch_setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    pkg = get_package_share_directory('gridbased_dmpc')
    sim_time = {'use_sim_time': True}
    number_tb3s = int(arg('number_tb3s'))
    if number_tb3s > len(POSES):
        raise RuntimeError('number_tb3s = %d, but only %d initial poses are defined' % (number_tb3s, len(POSES)))

    gz_args = '-r ' + os.path.join(pkg, 'worlds', 'industry.world')
    if arg('gui').lower() != 'true':
        gz_args = '-s ' + gz_args
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': gz_args, 'on_exit_shutdown': 'true'}.items())

    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='clock_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
        output='screen')

    map_server = Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        parameters=[{'yaml_filename': os.path.join(pkg, 'maps', 'map.yaml')}, sim_time],
        output='screen')
    map_lifecycle = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_map',
        parameters=[{'autostart': True, 'node_names': ['map_server']}, sim_time],
        output='screen')

    global_planner = Node(
        package='gridbased_dmpc',
        executable='global_planner',
        name='global_planner',
        parameters=[{'min_distance': float(arg('min_distance')),
                     'fq_update_global_path': float(arg('fq_update_global_path')),
                     'increment': int(arg('increment')),
                     'number_tb3s': number_tb3s,
                     'inflate_radius': float(arg('inflate_radius'))},
                    sim_time],
        output='screen')

    offline_set_computation = Node(
        package='gridbased_dmpc',
        executable='offline_set_computation',
        name='offline_set_computation',
        parameters=[{'increment': int(arg('increment')),
                     'map_resolution': float(arg('map_resolution')),
                     'min_distance': float(arg('min_distance')),
                     'Ts_robot': float(arg('Ts_robot')),
                     'v_max': float(arg('v_max')),
                     'w_max': float(arg('w_max'))},
                    sim_time],
        output='screen')

    scheduler = Node(
        package='gridbased_dmpc',
        executable='fake_scheduler',
        name='scheduler',
        parameters=[{'number_tb3s': number_tb3s,
                     'fs_scheduler': float(arg('fs_scheduler'))},
                    sim_time],
        output='screen')

    actions = [gazebo, clock_bridge, map_server, map_lifecycle, global_planner, offline_set_computation, scheduler]

    if arg('rviz').lower() == 'true':
        actions.append(Node(
            package='rviz2',
            executable='rviz2',
            name='rviz',
            arguments=['-d', os.path.join(pkg, 'rviz', 'multi_tb3.rviz')],
            parameters=[sim_time],
            output='screen'))

    passed = ['model', 'min_distance', 'increment', 'Ts_robot', 'lidar_update_rate', 'v_max', 'w_max',
              'map_resolution', 'number_tb3s', 'inflate_radius']
    for i in range(1, number_tb3s + 1):
        x, y, z, yaw = POSES[i - 1]
        robot_args = {name: arg(name) for name in passed}
        robot_args.update({'tb3_id': str(i), 'tf_prefix': 'tb3_%d' % i,
                           'x': str(x), 'y': str(y), 'z': str(z), 'yaw': str(yaw)})
        actions.append(GroupAction([
            PushRosNamespace('tb3_%d' % i),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'tb3_sim.launch.py')),
                launch_arguments=robot_args.items()),
        ]))

    return actions


def generate_launch_description():
    pkg = get_package_share_directory('gridbased_dmpc')
    models = [os.path.join(pkg, 'models'),
              os.path.join(get_package_share_directory('turtlebot3_gazebo'), 'models')]
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in ARGUMENTS.items()]
        + [AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', path) for path in models]
        + [OpaqueFunction(function=launch_setup)])
