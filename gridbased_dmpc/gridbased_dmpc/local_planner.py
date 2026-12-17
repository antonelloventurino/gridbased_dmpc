#!/usr/bin/env python3
import time
from threading import Semaphore

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, Vector3
from nav_msgs.msg import Odometry, Path
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Header

import gridbased_dmpc.transformations as u_tf
from gridbased_dmpc_interfaces.action import AngleTargetPoint, OSCSTarget


class LocalPlanner(Node):

    def __init__(self):
        super().__init__('local_planner_node')
        self.declare_parameter('tb3_id', 1)
        self.declare_parameter('Ts_robot', 0.5)
        self.declare_parameter('number_tb3s', 1)
        self.declare_parameter('increment', 12)
        self.declare_parameter('min_distance', 0.01)
        self.declare_parameter('inflate_radius', 0.1)
        tb3_id = self.get_parameter('tb3_id').value
        number_tb3s = self.get_parameter('number_tb3s').value
        increment = self.get_parameter('increment').value
        self.Ts = self.get_parameter('Ts_robot').value

        self.tb3_id = tb3_id
        self.neighbors = set(range(1, number_tb3s + 1))
        self.neighbors.difference_update({tb3_id})
        self.action_server_name = "local_gb_mpc"
        self.cb_group = ReentrantCallbackGroup()
        self.client = ActionClient(self, AngleTargetPoint, self.action_server_name, callback_group=self.cb_group)
        self.current_p = []
        self.current_p_neighbors = {i: [] for i in self.neighbors}
        self.current_path = []
        self.current_waypoint = []
        self.R = increment * 0.05
        self.min_distance = self.get_parameter('min_distance').value
        self.inflate_radius = self.get_parameter('inflate_radius').value
        self.got_scan = False
        self.angles = []
        self.point_clouds = set()
        self.yaw = 0
        self.plot_oscs = ActionClient(self, OSCSTarget, "/oscs_plot_service", callback_group=self.cb_group)
        self.semaphore_scan = Semaphore(1)
        self.admissible_angles = np.round(np.array([0.0, 45.0, 90.0, 135.0, 180.0, -45.0, -90.0, -135.0]) * np.pi / 180, 3)
        self.create_subscription(Path, "global_planner/path", self.path_callback, 2, callback_group=self.cb_group)
        self.create_subscription(Odometry, "odom", self.odom_callback, 10, callback_group=self.cb_group)
        self.create_subscription(LaserScan, "scan", self.scan_callback, 10, callback_group=self.cb_group)
        self.path_pub = self.create_publisher(Path, "local_planner/path", 2)
        for i in self.neighbors:
            self.create_subscription(Odometry, "/tb3_" + str(i) + "/odom",
                                     lambda msg, k=i: self.odom_neighbor_callback(msg, k), 10,
                                     callback_group=self.cb_group)

        # main() of the ROS 1 node: wait for the odometry, the action server and the first global path,
        # send the first waypoint, then select a waypoint every Ts
        self.started = False
        self.path_received = False
        self.server_found = False
        self.running = False
        self.get_logger().info('Waiting for Local Grid Based MPC ' + self.action_server_name)
        self.timer = self.create_timer(self.Ts, self.run, callback_group=self.cb_group)

    def path_callback(self, msg):
        self.current_path = []
        for i in range(0, len(msg.poses)):
            p = [msg.poses[i].pose.position.x, msg.poses[i].pose.position.y, msg.poses[i].pose.position.z]
            self.current_path.append(p)
        self.path_received = True

    def scan_callback(self, msg):
        if len(self.current_p) < 1:
            return
        if not self.got_scan:
            self.got_scan = True
            angles_range = np.arange(msg.angle_min, msg.angle_max, msg.angle_increment)
            for i in range(0, len(angles_range)):
                self.angles.append(np.array([np.cos(angles_range[i]), np.sin(angles_range[i])]))

        R_z = u_tf.rot_z(self.yaw)
        with self.semaphore_scan:
            self.point_clouds = set()
            for i in range(0, len(self.angles)):
                if msg.ranges[i] == float('inf'):
                    continue
                pc = msg.ranges[i] * R_z @ self.angles[i] + self.current_p
                self.point_clouds.add((pc[0], pc[1]))

    def feedback_callback(self, feedback):
        self.get_logger().info(feedback.feedback.state)

    def publish_oscs(self, angle, p):
        goal = OSCSTarget.Goal()
        goal.point = Point(x=float(p[0]), y=float(p[1]), z=0.07)
        goal.angle = float(angle)
        goal.tb3_id = self.tb3_id
        self.plot_oscs.send_goal_async(goal)

    def publish_path(self, x):
        if len(x) < 1:
            return

        header = Header()
        header.frame_id = "map"
        header.stamp = self.get_clock().now().to_msg()

        path_msg = Path()
        path_msg.header = header
        for i in range(0, len(x)):
            pose_stamped = PoseStamped()

            pose_stamped.pose.position.x = float(x[i][0])
            pose_stamped.pose.position.y = float(x[i][1])
            pose_stamped.pose.position.z = float(x[i][2])

            path_msg.poses.append(pose_stamped)

        self.path_pub.publish(path_msg)

    def direction_distance(self, angle):
        # Normalize angle within [0, 2*pi]
        angle = angle % (2 * np.pi)

        # Check if angle is a multiple of pi/2
        if np.isclose(angle % (np.pi / 2), 0):
            return self.R * 1.1
        return np.sqrt(2) * self.R * 1.15

    def closest_angle(self, angle):
        return min(self.admissible_angles, key=lambda x: abs(x - angle))

    def send_goal(self, angle):
        goal = AngleTargetPoint.Goal()
        goal.angle = float(angle)
        goal.waypoint = Vector3(x=float(self.current_waypoint[0]), y=float(self.current_waypoint[1]),
                                z=float(self.current_waypoint[2]))
        self.client.send_goal_async(goal)
        self.publish_oscs(angle, self.current_waypoint)

    def is_waypoint_viable(self, waypoint):
        for neighbor in self.neighbors:
            if np.linalg.norm(np.array(self.current_p_neighbors[neighbor]) - np.array(waypoint[0:2])) <= self.inflate_radius:
                return False
        with self.semaphore_scan:
            for p in self.point_clouds:
                if np.linalg.norm(np.array(p) - np.array(waypoint[0:2])) <= self.inflate_radius:
                    return False
        return True

    def select_waypoint(self):
        start_time = time.time()
        path = np.array(self.current_path)
        distances = np.linalg.norm(path - np.array(self.current_waypoint), axis=1)
        idx = np.argmin(distances)

        idx_next = min(idx + 1, path.shape[0] - 1)
        next_point = self.current_path[idx_next]

        if np.linalg.norm(next_point[0:2] - np.array(self.current_p)) < self.min_distance:
            self.current_path = []
            return

        points = [self.current_waypoint, next_point]
        angle = round(np.arctan2(next_point[1] - self.current_waypoint[1], next_point[0] - self.current_waypoint[0]), 3)

        new_selected_waypoint = False
        if self.is_waypoint_viable(next_point) and np.linalg.norm(next_point[0:2] - np.array(self.current_p)) <= self.direction_distance(angle):
            self.current_waypoint = next_point
            new_selected_waypoint = True

        end_time = time.time() - start_time
        self.get_logger().info('Waypoint selected in t = %.4f sec' % end_time)

        if new_selected_waypoint:
            if angle not in self.admissible_angles:
                self.get_logger().warn("Found a non admissible direction, it is replaced with the closest admissible one")
                angle = self.closest_angle(angle)
            self.send_goal(angle)
        self.publish_path(points)

    def odom_callback(self, msg):
        p = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        self.current_p = p
        self.yaw = u_tf.quaternion_to_yaw(msg.pose.pose.orientation)

    def odom_neighbor_callback(self, msg, neighbor):
        p = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        self.current_p_neighbors[neighbor] = p

    def start(self):
        if len(self.current_p) < 1:
            return
        if not self.server_found:
            if not self.client.server_is_ready():
                return
            self.server_found = True
            self.get_logger().info('Local Grid Based MPC found...' + self.action_server_name)
        if not self.path_received or len(self.current_path) < 1:
            return

        # Send the first waypoint
        self.current_waypoint = self.current_path[0]
        angle = classify_angle(np.arctan2(self.current_waypoint[1] - self.current_p[1],
                                          self.current_waypoint[0] - self.current_p[0]))
        self.send_goal(angle)
        self.started = True

    def run(self):
        if self.running:
            return
        self.running = True
        try:
            if not self.started:
                self.start()
            elif len(self.current_path):
                self.select_waypoint()
        finally:
            self.running = False


def classify_angle(angle):
    # Normalize the angle between 0 and 2*pi
    angle = angle % (2 * np.pi)

    # Define arrays of right and inclined angles
    right_angles = np.array([k * np.pi / 2 for k in range(4)])
    inclined_angles = np.array([np.pi / 4 + k * np.pi / 2 for k in range(4)])

    # Calculate the minimum distance to each category
    min_dist_right = np.min(np.abs(angle - right_angles))
    min_dist_inclined = np.min(np.abs(angle - inclined_angles))
    return 0 if min_dist_right < min_dist_inclined else np.pi / 4


def main(args=None):
    rclpy.init(args=args)
    node = LocalPlanner()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
