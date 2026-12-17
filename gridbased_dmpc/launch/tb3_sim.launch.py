from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, TextSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    # Definizione degli argomenti di lancio
    launch_arguments = [
        DeclareLaunchArgument('model', default_value='waffle'),
        DeclareLaunchArgument('tf_prefix', default_value='tb3_1'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='0.0'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('Ts_robot', default_value='0.5'),
        DeclareLaunchArgument('v_max', default_value='0.26'),
        DeclareLaunchArgument('w_max', default_value='1.82'),
        DeclareLaunchArgument('tb3_id', default_value='1'),
        DeclareLaunchArgument('map_resolution', default_value='0.05'),
        DeclareLaunchArgument('increment', default_value='12'),
        DeclareLaunchArgument('inflate_radius', default_value='0.1'),
        DeclareLaunchArgument('min_distance', default_value='0.01'),
        DeclareLaunchArgument('lidar_update_rate', default_value='2'),
        DeclareLaunchArgument('number_tb3s', default_value='1')
    ]

    # Nodo per lo stato del robot
    #PathJoinSubstitution([
    #        LaunchConfiguration('tf_prefix'),
    #        'robot_state_publisher' # TextSubstitution(text='robot_state_publisher')
    #    ]),
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        parameters=[
            {
                'publish_frequency': 1.0,
            	'frame_prefix': LaunchConfiguration('tf_prefix'),
                'tf_prefix': LaunchConfiguration('tf_prefix')
            },
            {
                'robot_description': PathJoinSubstitution([
                    FindPackageShare('gridbased_dmpc'),
                    'urdf',
                    TextSubstitution(text='turtlebot3_'),
                    LaunchConfiguration('model'),
                    TextSubstitution(text='.urdf.xacro')
                ])
            }
        ],
        output='screen'
    )
    
    """
    spawn_entity_node = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        name='spawn_entity',
        arguments=[
            '-entity', tf_prefix,
            '-x', x,
            '-y', y,
            '-z', z,
            '-Y', yaw,
            '-topic', 'robot_description'
        ],
        remappings=[
            ('/tf', 'tf'),
            ('/tf_static', 'tf_static')
        ]
    )
    """
    
    # Nodo per il modello spawn di TurtleBot3
    #name=PathJoinSubstitution([
    #        LaunchConfiguration('tf_prefix'),
    #        '_spawn_urdf'
    #    ]),
    """spawn_model = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        name='spawn_entity',
        arguments=[
            '-entity', LaunchConfiguration('tf_prefix'),
            '-x', LaunchConfiguration('x'),
            '-y', LaunchConfiguration('y'),
            '-z', LaunchConfiguration('z'),
            '-Y', LaunchConfiguration('yaw'),
            '-param', 'robot_description',
            '-robot_namespace', LaunchConfiguration('tf_prefix')
        ],
        output='screen'
    )"""
    
    spawn_model = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_entity',
        arguments=[
            '-name', LaunchConfiguration('tf_prefix'),              # Nome entità in gazebo
            '-x', LaunchConfiguration('x'),
            '-y', LaunchConfiguration('y'),
            '-z', LaunchConfiguration('z'),
            '-Y', LaunchConfiguration('yaw'),
            '-topic', 'robot_description',                         # <-- Cambia -param in -topic
            '-namespace', LaunchConfiguration('tf_prefix')
        ],
        output='screen'
    )

    
    # Nodo per il transform statico
    static_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='map_odom_tf',
        arguments=[
            '0', '0', '0.1', '0', '0', '0', '1',
            'map', PathJoinSubstitution([
                LaunchConfiguration('tf_prefix'),
                TextSubstitution(text='/odom')
            ])
        ],
        output='screen'
    )

    
    # Nodi specifici del pacchetto gridbased_dmpc
    local_gb_mpc = Node(
        package='gridbased_dmpc',
        executable='local_gb_mpc',
        name='local_gb_mpc',
        parameters=[
            {'min_distance': LaunchConfiguration('min_distance')},
            {'Ts_robot': LaunchConfiguration('Ts_robot')},
            {'v_max': LaunchConfiguration('v_max')},
            {'w_max': LaunchConfiguration('w_max')},
            {'tb3_id': LaunchConfiguration('tb3_id')},
            {'increment': LaunchConfiguration('increment')},
            {'map_resolution': LaunchConfiguration('map_resolution')}
        ]
    )

    
    local_planner = Node(
        package='gridbased_dmpc',
        executable='local_planner',
        name='local_planner',
        parameters=[
            {'increment': LaunchConfiguration('increment')},
            {'min_distance': LaunchConfiguration('min_distance')},
            {'Ts_robot': LaunchConfiguration('Ts_robot')},
            {'number_tb3s': LaunchConfiguration('number_tb3s')},
            {'tb3_id': LaunchConfiguration('tb3_id')},
            {'inflate_radius': LaunchConfiguration('inflate_radius')}
        ]
    )

    return LaunchDescription(launch_arguments + [
        robot_state_publisher,
        spawn_model,
        static_tf,
        local_gb_mpc,
        local_planner
    ])

