# Grid-Based Distributed Model Predictive Control for Fleets of Mobile Robots

[![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros)](https://docs.ros.org/en/jazzy/)
[![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-F58113)](https://gazebosim.org/docs/harmonic/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![IEEE T-ASE](https://img.shields.io/badge/IEEE%20T--ASE-10.1109%2FTASE.2025.3609637-00629B)](https://doi.org/10.1109/TASE.2025.3609637)
[![IEEE ETFA](https://img.shields.io/badge/IEEE%20ETFA-10.1109%2FETFA61755.2024.10710915-00629B)](https://doi.org/10.1109/ETFA61755.2024.10710915)

ROS 2 implementation of the grid-based receding horizon control architecture published in
*IEEE Transactions on Automation Science and Engineering* (2025). A fleet of differential-drive robots (TurtleBot3)
carries out logistics tasks in a factory, where aisles are shared with static obstacles, moving obstacles and
workers. The robots plan on a common grid graph, which is updated online with their LiDAR scans, while each robot
computes its own control input with a receding horizon controller whose sets are computed offline in closed form.
As a consequence, every control step requires little computation and memory.

[![Three TurtleBot3 robots in the Gazebo factory and in RViz](demo.gif)](https://youtu.be/qxSR5yKBJ-w)

Videos: [simulation in ROS 2 and Gazebo](https://youtu.be/qxSR5yKBJ-w), [experimental validation with real robots](https://youtu.be/fMfCWWTYCxM).

## How it works

<p align="center"><img src="docs/architecture.png" width="380" alt="Control architecture"></p>

- **Global planner** (`global_planner`). It discretizes the occupancy grid map into a graph of equally spaced vertices
  and removes the vertices close to the obstacles detected by the LiDAR of each robot. It then assigns every robot a
  conflict-free shortest path (A* with priorities), in which each vertex is reserved for the time interval during
  which the robot occupies it.
- **Local planner** (`local_planner`, one per robot). It selects the next waypoint among the vertices of the path
  adjacent to the robot, discarding those too close to other robots or to the obstacles in the current scan.
- **Controller** (`local_gb_mpc`, one per robot). It steers the robot towards the waypoint with a receding horizon
  law on the feedback-linearized unicycle model, under velocity constraints. The sequences of one-step controllable
  sets it uses are computed offline by `offline_set_computation`.
- **Scheduler** (`fake_scheduler`). It sends each robot a sequence of goals among the stations of the factory.

In RViz, the cyan dots are the vertices of the graph, the red and green dots are the vertices removed and restored by
each scan, the lines are the global and local paths, and the circles centred on the current waypoint of each robot
are its one-step controllable sets.

## Quick start
Requirements: Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic (`ros-jazzy-ros-gz`), `ros-jazzy-navigation2` and
`turtlebot3_gazebo` for Jazzy (tested with `turtlebot3_simulations` built from source, branch `jazzy`).
```
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone -b jazzy https://github.com/antonelloventurino/gridbased_dmpc.git
pip3 install -r gridbased_dmpc/requirements.txt          # numpy, scipy, cvxpy
cd ~/ros2_ws && source /opt/ros/jazzy/setup.bash
colcon build --packages-up-to gridbased_dmpc && source install/setup.bash
ros2 launch gridbased_dmpc main_multi.launch.py
```
If `turtlebot3_gazebo` is built from source, source its workspace before building.
The launch file starts Gazebo, RViz and three robots. Options are `gui:=false` (Gazebo without its window),
`rviz:=false` and `number_tb3s:=1..3`. The models of the factory and of the TurtleBot3 are added to
`GZ_SIM_RESOURCE_PATH` by the launch file.

If the robots are not spawned and the log repeats `Requesting list of world names`, the Gazebo processes do not
discover each other on the network interface (VPN, Docker bridges). Run on the loopback interface:
```
export GZ_IP=127.0.0.1
```

## Packages
- `gridbased_dmpc`: nodes, launch files, map, Gazebo world and models.
- `gridbased_dmpc_interfaces`: messages, services and actions used by the nodes.

This branch (`jazzy`) ports to ROS 2 Jazzy and Gazebo Harmonic the ROS 1 Noetic package of the
[`main`](https://github.com/antonelloventurino/gridbased_dmpc/tree/main) branch. The control and planning code is the
one of `main`, except for the graph update and the choice among paths of equal length listed below.

## Differences from the ROS 1 package
- Gazebo Harmonic replaces Gazebo Classic. The robot is the TurtleBot3 model of `turtlebot3_gazebo`; the launch file
  puts its topics and frames in the namespace `tb3_<i>`. The odometry is the pose of the robot in the world, as with
  `odometrySource = world` in the ROS 1 package (OdometryPublisher system).
- The world adds a ground plane, which Gazebo Classic took from `empty_world.launch`.
- `local_gb_mpc` waits for `/oscs_service` without the 60 s timeout of the ROS 1 node: the service exists only after
  the global planner has received the first odometry, and Gazebo Harmonic can take longer to start.
- The action server of `local_gb_mpc` keeps the behaviour of the ROS 1 `SimpleActionServer`: a new goal preempts the
  goal being executed.
- When a robot updates the grid graph with its LiDAR scan, the global planner keeps the vertices occupied by all the
  robots, the robot that produced the scan included. In the ROS 1 package only the vertices of the other robots were
  kept: an obstacle seen within about 0.4 m of a robot removed the vertex of the robot itself, A* had no start vertex
  and the robot stayed still.
- Among the shortest paths of equal length, the A* of the global planner keeps the one that shares more vertices with
  the previous path of the same robot, and its heuristic is the length of the shortest path on the grid without
  obstacles. In the ROS 1 package the choice among paths of equal length was arbitrary, so at each update the path
  could switch to an equivalent one and the robot changed direction for no reason.

## Citing this Work
If you find this software useful for your research or development, please cite the following works:
- A. Venturino, L. Filice, G. Mezzatesta, F. Tedesco and G. Franzè, "Coordination of fleets of autonomous vehicles for logistics operations in industrial environments: a grid-based receding horizon control approach," *IEEE Transactions on Automation Science and Engineering*, vol. 22, pp. 21083-21097, 2025, doi: [10.1109/TASE.2025.3609637](https://doi.org/10.1109/TASE.2025.3609637).
```
@ARTICLE{Venturino2025Coordination,
author={Venturino, Antonello and Filice, Luigino and Mezzatesta, Giovanni and Tedesco, Francesco and Franzè, Giuseppe},
title={Coordination of fleets of autonomous vehicles for logistics operations in industrial environments: a grid-based receding horizon control approach},
journal={IEEE Transactions on Automation Science and Engineering},
booktitle={},
year={2025},
volume={22},
number={},
pages={21083-21097},
doi={10.1109/TASE.2025.3609637},
publisher={},
month={},
note={}
}
```
- A. Venturino, L. Filice and G. Franzè, "Grid-Based Receding Horizon Control for Unicycle Robots Under Logistic Operations," 2024 IEEE 29th International Conference on Emerging Technologies and Factory Automation (ETFA), Padova, Italy, 2024, pp. 1-7, doi: [10.1109/ETFA61755.2024.10710915](https://doi.org/10.1109/ETFA61755.2024.10710915).
```
@INPROCEEDINGS{venturino2024grid,
    author={Venturino, Antonello and Filice, Luigino and Franzè, Giuseppe},
    booktitle={2024 IEEE 29th International Conference on Emerging Technologies and Factory Automation (ETFA)},
    title={Grid-Based Receding Horizon Control for Unicycle Robots Under Logistic Operations},
    year={2024},
    volume={},
    number={},
    pages={1-7},
    doi={10.1109/ETFA61755.2024.10710915}
}
```

## License
This project is licensed under the BSD 3-Clause License - see the [LICENSE](LICENSE) file for details.

## Contact Information
[Antonello Venturino](http://antonelloventurino.me/en/contact-me/)\
Emails:
- posta (at) antonelloventurino (.) me
- antonello (.) venturino (at) unical (.) it
