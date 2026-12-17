import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, AppendEnvironmentVariable
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, TextSubstitution
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    # Dichiarazione degli argomenti di lancio
    launch_arguments = [
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('model', default_value='waffle'),
        DeclareLaunchArgument('number_tb3s', default_value='3'),
        DeclareLaunchArgument('Ts_robot', default_value='0.5'),
        DeclareLaunchArgument('lidar_update_rate', default_value='2'),
        DeclareLaunchArgument('v_max', default_value='0.26'),
        DeclareLaunchArgument('w_max', default_value='1.82'),
        DeclareLaunchArgument('inflate_radius', default_value='0.1'),
        DeclareLaunchArgument('map_resolution', default_value='0.05'),
        DeclareLaunchArgument('increment', default_value='12'),
        DeclareLaunchArgument('min_distance', default_value='0.01'),
        DeclareLaunchArgument('fq_update_global_path', default_value='0.5'),
        DeclareLaunchArgument('fs_scheduler', default_value='0.5')
    ]

    """
    # Gazebo: mondo e configurazioni
    gazebo = IncludeLaunchDescription(
       PythonLaunchDescriptionSource([
           PathJoinSubstitution([FindPackageShare('gazebo_ros'), 'launch', 'gazebo.launch.py'])
       ]),
       launch_arguments={
           'world': PathJoinSubstitution([
               FindPackageShare('gridbased_dmpc'), 'worlds', 'industry.world'
           ]),
           'paused': 'false',
           'use_sim_time': 'true',
           'gui': LaunchConfiguration('gui'),
           'headless': 'false',
           'debug': 'false'
       }.items()
    )"""
    
    # Ottieni la directory del tuo pacchetto con il mondo
    world_path = os.path.join(
        get_package_share_directory('gridbased_dmpc'),
        'worlds',
        'industry.world'
    )

    # Percorso al pacchetto ros_gz_sim
    ros_gz_sim_path = get_package_share_directory('ros_gz_sim')

    # Comando per avviare il mondo con gz_sim (Harmonic)
    gzserver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_path, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={
            'gz_args': f'-r -s -v4 {world_path}',
            'on_exit_shutdown': 'true'
        }.items()
    )

    # Client grafico opzionale
    gzclient = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_path, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={
            'gz_args': '-g -v4',
            'on_exit_shutdown': 'true'
        }.items()
    )

    # Aggiunge la directory dei modelli (opzionale se usi modelli custom)
    set_gz_resource_path = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH',
        os.path.join(
            get_package_share_directory('gridbased_dmpc'),
            'models'
        )
    )

    # Nodo del map server
    map_server = Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        parameters=[{
            'yaml_filename': PathJoinSubstitution([FindPackageShare('gridbased_dmpc'), 'maps', 'map.yaml'])
        }],
        output='screen'
    )

    # Nodo di RViz
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz',
        arguments=['-d', PathJoinSubstitution([FindPackageShare('gridbased_dmpc'), 'rviz', 'multi_tb3.rviz'])],
        output='screen'
    )

    # Nodi personalizzati del pacchetto gridbased_dmpc
    global_planner = Node(
        package='gridbased_dmpc',
        executable='global_planner',
        name='global_planner',
        parameters=[
            {'min_distance': LaunchConfiguration('min_distance')},
            {'fq_update_global_path': LaunchConfiguration('fq_update_global_path')},
            {'increment': LaunchConfiguration('increment')},
            {'number_tb3s': LaunchConfiguration('number_tb3s')},
            {'inflate_radius': LaunchConfiguration('inflate_radius')}
        ],
        output='screen'
    )

    offline_set_computation = Node(
        package='gridbased_dmpc',
        executable='offline_set_computation',
        name='offline_set_computation',
        parameters=[
            {'increment': LaunchConfiguration('increment')},
            {'map_resolution': LaunchConfiguration('map_resolution')},
            {'min_distance': LaunchConfiguration('min_distance')},
            {'Ts_robot': LaunchConfiguration('Ts_robot')},
            {'v_max': LaunchConfiguration('v_max')},
            {'w_max': LaunchConfiguration('w_max')}
        ],
        output='screen'
    )

    scheduler = Node(
        package='gridbased_dmpc',
        executable='fake_scheduler',
        name='scheduler',
        parameters=[
            {'number_tb3s': LaunchConfiguration('number_tb3s')},
            {'fs_scheduler': LaunchConfiguration('fs_scheduler')}
        ],
        output='screen'
    )

    # Gruppi per ogni TurtleBot3
    tb3_groups = []
    for i in range(1, 4):  # Tre TurtleBot3
        tb3_groups.append(
            GroupAction([
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource([
                        PathJoinSubstitution([FindPackageShare('gridbased_dmpc'), 'launch', 'tb3_sim.launch.py'])
                    ]),
                    launch_arguments={
                        'model': LaunchConfiguration('model'),
                        'tb3_id': TextSubstitution(text=str(i)),
                        'tf_prefix': TextSubstitution(text=f'tb3_{i}'),
                        'x': '0.0',
                        'y': TextSubstitution(text=str((i - 1) * 1.0)),
                        'z': '0.0',
                        'yaw': '0.0',
                        'min_distance': LaunchConfiguration('min_distance'),
                        'increment': LaunchConfiguration('increment'),
                        'Ts_robot': LaunchConfiguration('Ts_robot'),
                        'lidar_update_rate': LaunchConfiguration('lidar_update_rate'),
                        'v_max': LaunchConfiguration('v_max'),
                        'w_max': LaunchConfiguration('w_max'),
                        'map_resolution': LaunchConfiguration('map_resolution'),
                        'number_tb3s': LaunchConfiguration('number_tb3s'),
                        'inflate_radius': LaunchConfiguration('inflate_radius')
                    }.items()
                )
            ])
        )

    return LaunchDescription(launch_arguments + [
        set_gz_resource_path,
        gzserver,
        #gzclient,
        map_server,
        rviz,
        global_planner,
        offline_set_computation,
        scheduler
    ] + tb3_groups)

