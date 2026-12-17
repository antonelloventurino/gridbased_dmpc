"""One TurtleBot3 of the fleet: Gazebo model, ROS-Gazebo bridge, TF and the local nodes of the robot.

Include it inside the namespace tb3_<tb3_id> (see main_multi.launch.py).
"""
import os
import tempfile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGUMENTS = {
    'model': 'waffle',
    'tf_prefix': 'tb3_1',
    'x': '0.0',
    'y': '0.0',
    'z': '0.0',
    'yaw': '0.0',
    'Ts_robot': '0.5',  # Sampling time
    'v_max': '0.26',  # Maximum linear velocity
    'w_max': '1.82',  # Maximum angular velocity
    'tb3_id': '1',
    'map_resolution': '0.05',  # Delta r
    'increment': '12',  # R / (Delta r)
    'inflate_radius': '0.1',  # R_F
    'min_distance': '0.01',
    'lidar_update_rate': '2',  # Ts^-1
    'number_tb3s': '1',
}


def robot_sdf(model, ns, lidar_update_rate):
    """SDF of the TurtleBot3 of turtlebot3_gazebo with topics and frames in the namespace ns.

    In Gazebo Harmonic the topics written in the model are global: without the namespace all the robots
    would share cmd_vel, odom and scan. As in the ROS 1 package (odometrySource = world), the odometry is the
    pose of the robot in the world, published by the OdometryPublisher system.
    """
    path = os.path.join(get_package_share_directory('turtlebot3_gazebo'), 'models', 'turtlebot3_' + model,
                        'model.sdf')
    tree = ET.parse(path)
    sdf_model = tree.getroot().find('model')
    sdf_model.set('name', ns)

    for sensor in sdf_model.iter('sensor'):
        topic = sensor.find('topic')
        if topic is not None:
            topic.text = '/%s/%s' % (ns, topic.text.strip().lstrip('/'))
        frame = sensor.find('gz_frame_id')
        if frame is not None:
            frame.text = '%s/%s' % (ns, frame.text.strip())
        if sensor.get('type') in ('gpu_lidar', 'lidar', 'gpu_ray', 'ray'):
            sensor.find('update_rate').text = str(lidar_update_rate)
        camera_info = sensor.find('camera/camera_info_topic')
        if camera_info is not None:
            camera_info.text = '/%s/%s' % (ns, camera_info.text.strip())

    for plugin in sdf_model.findall('plugin'):
        name = plugin.get('name')
        if name == 'gz::sim::systems::DiffDrive':
            plugin.find('topic').text = '/%s/cmd_vel' % ns
            # the odometry of the wheels starts from the spawn pose: it is not bridged
            plugin.find('odom_topic').text = '/%s/wheel_odom' % ns
            plugin.find('tf_topic').text = '/%s/wheel_tf' % ns
            plugin.find('frame_id').text = '%s/odom' % ns
            plugin.find('child_frame_id').text = '%s/base_footprint' % ns
        elif name == 'gz::sim::systems::JointStatePublisher':
            plugin.find('topic').text = '/%s/joint_states' % ns

    odometry = ET.SubElement(sdf_model, 'plugin', {'filename': 'gz-sim-odometry-publisher-system',
                                                   'name': 'gz::sim::systems::OdometryPublisher'})
    for tag, text in (('odom_frame', '%s/odom' % ns), ('robot_base_frame', '%s/base_footprint' % ns),
                      ('odom_topic', '/%s/odom' % ns), ('tf_topic', '/%s/tf' % ns),
                      ('odom_publish_frequency', '30'), ('dimensions', '2')):
        ET.SubElement(odometry, tag).text = text

    fd, out = tempfile.mkstemp(prefix='gridbased_dmpc_%s_' % ns, suffix='.sdf')
    with os.fdopen(fd, 'w') as f:
        f.write(ET.tostring(tree.getroot(), encoding='unicode'))
    return out


def launch_robot(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    ns = arg('tf_prefix')
    model = arg('model')
    sim_time = {'use_sim_time': True}

    spawn_model = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_urdf_' + ns,
        arguments=['-name', ns, '-file', robot_sdf(model, ns, arg('lidar_update_rate')),
                   '-x', arg('x'), '-y', arg('y'), '-z', arg('z'), '-Y', arg('yaw')],
        output='screen')

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='bridge_' + ns,
        arguments=['/%s/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry' % ns,
                   '/%s/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan' % ns,
                   '/%s/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist' % ns,
                   '/%s/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V' % ns,
                   '/%s/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model' % ns],
        remappings=[('/%s/tf' % ns, '/tf')],
        parameters=[sim_time],
        output='screen')

    urdf = os.path.join(get_package_share_directory('turtlebot3_description'), 'urdf',
                        'turtlebot3_%s.urdf' % model)
    with open(urdf) as f:
        robot_description = f.read()
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher_' + ns,
        parameters=[{'publish_frequency': 1.0, 'frame_prefix': ns + '/', 'robot_description': robot_description},
                    sim_time],
        output='screen')

    static_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='map_%s_odom_tf' % ns,
        arguments=['--z', '0.1', '--frame-id', 'map', '--child-frame-id', ns + '/odom'],
        parameters=[sim_time])

    local_gb_mpc = Node(
        package='gridbased_dmpc',
        executable='local_gb_mpc',
        name='local_gb_mpc',
        parameters=[{'min_distance': float(arg('min_distance')),
                     'Ts_robot': float(arg('Ts_robot')),
                     'v_max': float(arg('v_max')),
                     'w_max': float(arg('w_max')),
                     'tb3_id': int(arg('tb3_id')),
                     'increment': int(arg('increment')),
                     'map_resolution': float(arg('map_resolution'))},
                    sim_time],
        output='screen')

    local_planner = Node(
        package='gridbased_dmpc',
        executable='local_planner',
        name='local_planner',
        parameters=[{'increment': int(arg('increment')),
                     'min_distance': float(arg('min_distance')),
                     'Ts_robot': float(arg('Ts_robot')),
                     'number_tb3s': int(arg('number_tb3s')),
                     'tb3_id': int(arg('tb3_id')),
                     'inflate_radius': float(arg('inflate_radius'))},
                    sim_time],
        output='screen')

    return [spawn_model, bridge, robot_state_publisher, static_tf, local_gb_mpc, local_planner]


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in ARGUMENTS.items()]
        + [OpaqueFunction(function=launch_robot)])
