import rclpy
from rclpy.node import Node
import numpy as np
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped, Point, Vector3
from sensor_msgs.msg import LaserScan
from rclpy.action import ActionClient
from gridbased_dmpc_interfaces.action import AngleTargetPoint, OSCSTarget
from threading import Semaphore
import gridbased_dmpc.transformations as u_tf
import time


class LocalPlanner(Node):

    def __init__(self):
        super().__init__('local_planner_node')

        # Declare parameters
        self.declare_parameter('tb3_id', 0)
        self.declare_parameter('number_tb3s', 1)
        self.declare_parameter('increment', 12)
        self.declare_parameter('inflate_radius', 0.1)
        self.declare_parameter('min_distance', 0.1)
        self.declare_parameter('Ts_robot', 0.1)

        # Initialize parameters
        self.tb3_id = self.get_parameter('tb3_id').get_parameter_value().integer_value
        self.number_tb3s = self.get_parameter('number_tb3s').get_parameter_value().integer_value
        self.increment = self.get_parameter('increment').get_parameter_value().integer_value
        self.inflate_radius = self.get_parameter('inflate_radius').get_parameter_value().double_value
        self.min_distance = self.get_parameter('min_distance').get_parameter_value().double_value
        self.Ts = self.get_parameter('Ts_robot').get_parameter_value().double_value
        self.R = self.increment * 0.05

        # Initialize variables
        self.neighbors = set(range(1, self.number_tb3s + 1))
        self.neighbors.difference_update({self.tb3_id})
        self.current_p = []
        self.current_p_neighbors = {i: [] for i in self.neighbors}
        self.current_path = []
        self.current_waypoint = []
        self.got_scan = False
        self.angles = []
        self.point_clouds = set()
        self.yaw = 0
        self.semaphore_scan = Semaphore(1)
        self.admissible_angles = np.round(
            np.array([0.0, 45.0, 90.0, 135.0, 180.0, -45.0, -90.0, -135.0]) * np.pi / 180, 3)

        # Action clients
        self.angle_action_client = ActionClient(self, AngleTargetPoint, "local_gb_mpc")
        self.oscs_action_client = ActionClient(self, OSCSTarget, "oscs_plot_service")

        # Publishers and subscribers
        self.path_pub = self.create_publisher(Path, "local_planner/path", 10)
        self.create_subscription(Path, "global_planner/path", self.path_callback, 10)
        self.create_subscription(Odometry, "odom", self.odom_callback, 10)
        self.create_subscription(LaserScan, "scan", self.scan_callback, 10)
        for i in self.neighbors:
            self.create_subscription(Odometry, f"/tb3_{i}/odom", lambda msg, i=i: self.odom_neighbor_callback(msg, i), 10)

    def path_callback(self, msg):
        self.current_path = [[pose.pose.position.x, pose.pose.position.y, pose.pose.position.z] for pose in msg.poses]

    def scan_callback(self, msg):
        if not self.got_scan:
            self.got_scan = True
            angles_range = np.arange(msg.angle_min, msg.angle_max, msg.angle_increment)
            self.angles = [np.array([np.cos(angle), np.sin(angle)]) for angle in angles_range]

        R_z = u_tf.rot_z(self.yaw)
        with self.semaphore_scan:
            self.point_clouds = set()
            for i, angle in enumerate(self.angles):
                if msg.ranges[i] == float('inf'):
                    continue
                pc = msg.ranges[i] * R_z @ angle + self.current_p
                self.point_clouds.add((pc[0], pc[1]))

    def odom_callback(self, msg):
        self.current_p = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        self.yaw = u_tf.quaternion_to_yaw(msg.pose.pose.orientation)

    def odom_neighbor_callback(self, msg, neighbor):
        self.current_p_neighbors[neighbor] = [msg.pose.pose.position.x, msg.pose.pose.position.y]

    def publish_path(self, path):
        if not path:
            return

        path_msg = Path()
        path_msg.header.frame_id = "map"
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.poses = [PoseStamped(pose=PoseStamped().pose, header=path_msg.header) for pose in path]

        self.path_pub.publish(path_msg)

    def send_goal(self, angle):
        goal_msg = AngleTargetPoint.Goal()
        goal_msg.angle = angle
        goal_msg.waypoint.x = self.current_waypoint[0]
        goal_msg.waypoint.y = self.current_waypoint[1]
        goal_msg.waypoint.z = self.current_waypoint[2]
        self.angle_action_client.send_goal_async(goal_msg)
        self.publish_oscs(angle, self.current_waypoint)

    def publish_oscs(self, angle, p):
        goal_msg = OSCSTarget.Goal()
        goal_msg.point = Point(x=p[0], y=p[1], z=0.07)
        goal_msg.angle = angle
        goal_msg.tb3_id = self.tb3_id
        self.oscs_action_client.send_goal_async(goal_msg)

    def is_waypoint_viable(self, waypoint):
        for neighbor in self.neighbors:
            if np.linalg.norm(np.array(self.current_p_neighbors[neighbor]) - np.array(waypoint[:2])) <= self.inflate_radius:
                return False
        with self.semaphore_scan:
            for p in self.point_clouds:
                if np.linalg.norm(np.array(p) - np.array(waypoint[:2])) <= self.inflate_radius:
                    return False
        return True

    def select_waypoint(self):
        if not self.current_path:
            return

        start_time = time.time()
        path = np.array(self.current_path)
        distances = np.linalg.norm(path - np.array(self.current_waypoint), axis=1)
        idx = np.argmin(distances)

        idx_next = min(idx + 1, path.shape[0] - 1)
        next_point = self.current_path[idx_next]

        if np.linalg.norm(next_point[:2] - np.array(self.current_p)) < self.min_distance:
            self.current_path = []
            return

        points = [self.current_waypoint, next_point]
        angle = round(np.arctan2(next_point[1] - self.current_waypoint[1], next_point[0] - self.current_waypoint[0]), 3)

        if self.is_waypoint_viable(next_point):
            self.current_waypoint = next_point
            if angle not in self.admissible_angles:
                self.get_logger().warn("Found a non-admissible direction, replacing with closest admissible one")
                angle = self.closest_angle(angle)
            self.send_goal(angle)

        self.publish_path(points)
        self.get_logger().info(f"Waypoint selected in {time.time() - start_time:.4f} seconds")

    def closest_angle(self, angle):
        return min(self.admissible_angles, key=lambda x: abs(x - angle))


def main(args=None):
    rclpy.init(args=args)
    node = LocalPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

