import rclpy
from rclpy.node import Node
import numpy as np
from nav_msgs.msg import OccupancyGrid, Path, Odometry
from sensor_msgs.msg import PointCloud2, PointField, LaserScan
from std_msgs.msg import Header, ColorRGBA
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker
from threading import Semaphore
from gridbased_dmpc.graph import Graph
import gridbased_dmpc.transformations as u_tf
from gridbased_dmpc_interfaces.srv import EdgesList
from gridbased_dmpc_interfaces.msg import Edge
from scipy.ndimage import binary_dilation
import time
import traceback


class GlobalPlanner(Node):

    def __init__(self):
        super().__init__('global_planner_node')
        self.declare_parameter('inflate_radius', 0.1)
        self.declare_parameter('increment', 12)
        self.declare_parameter('number_tb3s', 3)
        self.declare_parameter('min_distance', 0.01)
        self.inflate_radius = self.get_parameter('inflate_radius').get_parameter_value().double_value
        self.increment = self.get_parameter('increment').get_parameter_value().integer_value
        self.number_tb3s = self.get_parameter('number_tb3s').get_parameter_value().integer_value
        self.min_distance = self.get_parameter('min_distance').get_parameter_value().double_value

        self.tb3s = set(range(1, self.number_tb3s + 1))
        self.path_pub = []
        self.lidar_segments_pub = []
        self.remove_vertex_pub = []
        self.add_vertex_pub = []
        self.graph_pub = self.create_publisher(PointCloud2, "global_planner/nodes", 10)
        self.costmap_pub = self.create_publisher(OccupancyGrid, "global_costmap", 10)
        self.g = Graph()
        self.p0 = {i: [] for i in range(0, self.number_tb3s)}
        self.yaw = {i: [] for i in range(0, self.number_tb3s)}
        self.goal = {i: [] for i in range(0, self.number_tb3s)}
        self.shortest_paths = {i: {} for i in range(0, self.number_tb3s)}
        self.graph_built = False
        self.semaphore_graph = Semaphore(1)
        self.map_received = False
        self.got_scan = False
        self.directions = [(self.inflate_radius * x, self.inflate_radius * y) for x, y in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]]
        self.width = 0
        self.height = 0
        self.resolution = 0
        self.origin = None
        self.costmap = None
        self.angles = []

        for i in self.tb3s:
            self.create_subscription(LaserScan, f"/tb3_{i}/scan", lambda msg, i=i-1: self.scan_callback(msg, i), 10)
            self.create_subscription(Odometry, f"/tb3_{i}/odom", lambda msg, i=i-1: self.odom_callback(msg, i), 10)
            self.create_subscription(PoseStamped, f"/tb3_{i}/goal", lambda msg, i=i-1: self.goal_callback(msg, i), 10)
            self.path_pub.append(self.create_publisher(Path, f"/tb3_{i}/global_planner/path", 10))
            self.lidar_segments_pub.append(self.create_publisher(Marker, f"/tb3_{i}/lidar_segments", 10))
            self.remove_vertex_pub.append(self.create_publisher(PointCloud2, f"/tb3_{i}/global_planner/remove_vertex", 10))
            self.add_vertex_pub.append(self.create_publisher(PointCloud2, f"/tb3_{i}/global_planner/add_vertex", 10))

    def goal_callback(self, msg, tb3_id):
        self.get_logger().info('New target goal received!')
        self.goal[tb3_id] = [msg.pose.position.x, msg.pose.position.y]

    def odom_callback(self, msg, tb3_id):
        self.p0[tb3_id] = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        self.yaw[tb3_id] = u_tf.quaternion_to_yaw(msg.pose.pose.orientation)

    def receive_map(self):
        msg = self.create_service_client(OccupancyGrid, "map")
        self.width = msg.info.width
        self.height = msg.info.height
        self.resolution = msg.info.resolution
        self.origin = msg.info.origin

        # Process map and publish
        self.publish_global_costmap()

    def run(self):
        for tb3_id in range(0, self.number_tb3s):
            if len(self.p0[tb3_id]) < 1:
                continue
            if not self.graph_built:
                self.build_graph()
                self.publish_vertices()
                self.compute_offline_sets()
            else:
                # Additional logic
                pass


def main(args=None):
    rclpy.init(args=args)
    node = GlobalPlanner()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

