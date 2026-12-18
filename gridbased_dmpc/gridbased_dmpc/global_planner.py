#!/usr/bin/env python3

import traceback
from threading import Semaphore

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.ndimage import binary_dilation
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker

import gridbased_dmpc.transformations as u_tf
from gridbased_dmpc.graph import Graph
from gridbased_dmpc_interfaces.msg import Edge
from gridbased_dmpc_interfaces.srv import EdgesList

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


class GlobalPlanner(Node):

    def __init__(self):
        super().__init__('global_planner_node')
        self.declare_parameter('inflate_radius', 0.1)
        self.declare_parameter('increment', 12)
        self.declare_parameter('number_tb3s', 3)
        self.declare_parameter('min_distance', 0.01)
        self.declare_parameter('fq_update_global_path', 0.5)
        self.inflate_radius = self.get_parameter('inflate_radius').value
        self.increment = self.get_parameter('increment').value
        self.number_tb3s = self.get_parameter('number_tb3s').value
        self.min_distance = self.get_parameter('min_distance').value
        fq_update_global_path = self.get_parameter('fq_update_global_path').value

        self.cb_group = ReentrantCallbackGroup()
        self.tb3s = set(range(1, self.number_tb3s + 1))
        self.path_pub = []
        self.lidar_segments_pub = []
        self.remove_vertex_pub = []
        self.add_vertex_pub = []
        self.graph_pub = self.create_publisher(PointCloud2, "global_planner/nodes", 2)
        self.width = 0
        self.height = 0
        self.resolution = 0
        self.directions = [(self.inflate_radius * x, self.inflate_radius * y)
                           for x, y in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]]
        self.origin = None
        self.costmap = None
        self.costmap_pub = self.create_publisher(OccupancyGrid, "global_costmap", LATCHED)
        self.g = Graph()
        self.p0 = {i: [] for i in range(0, self.number_tb3s)}
        self.yaw = {i: [] for i in range(0, self.number_tb3s)}
        self.goal = {i: [] for i in range(0, self.number_tb3s)}
        self.shortest_paths = {i: {} for i in range(0, self.number_tb3s)}
        self.graph_built = False
        self.semaphore_graph = Semaphore(1)
        self.map_received = False
        self.got_scan = False
        self.angles = []
        for i in self.tb3s:
            self.create_subscription(LaserScan, f"/tb3_{i}/scan",
                                     lambda msg, k=i - 1: self.scan_callback(msg, k), 10,
                                     callback_group=self.cb_group)
            self.create_subscription(Odometry, f"/tb3_{i}/odom",
                                     lambda msg, k=i - 1: self.odom_callback(msg, k), 10,
                                     callback_group=self.cb_group)
            self.create_subscription(PoseStamped, f"/tb3_{i}/goal",
                                     lambda msg, k=i - 1: self.goal_callback(msg, k), 10,
                                     callback_group=self.cb_group)
            self.path_pub.append(self.create_publisher(Path, f"/tb3_{i}/global_planner/path", 2))
            self.lidar_segments_pub.append(self.create_publisher(Marker, f"/tb3_{i}/lidar_segments", 10))
            self.remove_vertex_pub.append(
                self.create_publisher(PointCloud2, f"/tb3_{i}/global_planner/remove_vertex", 2))
            self.add_vertex_pub.append(
                self.create_publisher(PointCloud2, f"/tb3_{i}/global_planner/add_vertex", 2))

        self.set_computation_client = self.create_client(EdgesList, 'set_computation_service',
                                                         callback_group=self.cb_group)
        # rospy.wait_for_message("map", ...) in ROS 1: the map server publishes the map latched
        self.create_subscription(OccupancyGrid, "map", self.receive_map, LATCHED, callback_group=self.cb_group)
        self.timer = self.create_timer(1.0 / fq_update_global_path, self.run, callback_group=self.cb_group)
        self.running = False

    def stamp(self):
        return self.get_clock().now().to_msg()

    def goal_callback(self, msg, tb3_id):
        self.get_logger().info('New target goal received!')
        self.goal[tb3_id] = [msg.pose.position.x, msg.pose.position.y]

    def odom_callback(self, msg, tb3_id):
        self.p0[tb3_id] = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        self.yaw[tb3_id] = u_tf.quaternion_to_yaw(msg.pose.pose.orientation)

    def find_vertex(self, p):
        cx = -(p[0] + self.origin.position.x) / (self.resolution * self.increment)
        cy = -(p[1] + self.origin.position.y) / (self.resolution * self.increment)

        return round(cx), round(cy)

    def publish_lidar_segments(self, p0, points, rgbs, tb3_id):
        marker = Marker()
        marker.ns = "tb3_" + str(tb3_id)
        marker.header.frame_id = "map"
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.scale.x = 0.02
        marker.colors = []
        start_point = Point(x=float(p0[0]), y=float(p0[1]), z=0.0)

        for i in range(0, len(points)):
            color = ColorRGBA(r=float(rgbs[i][0]), g=float(rgbs[i][1]), b=float(rgbs[i][2]), a=0.4)
            marker.colors.append(color)
            marker.colors.append(color)

            end_point = Point(x=float(points[i][0]), y=float(points[i][1]), z=0.0)

            marker.points.append(start_point)
            marker.points.append(end_point)

        self.lidar_segments_pub[tb3_id - 1].publish(marker)

    def generate_points_along_segment(self, p, p_l, R):
        cell_p_x = round(-(p[0] + self.origin.position.x) / R)
        cell_p_y = round(-(p[1] + self.origin.position.y) / R)
        cell_p_l_x = round(-(p_l[0] + self.origin.position.x) / R)
        cell_p_l_y = round(-(p_l[1] + self.origin.position.y) / R)

        x0, y0 = cell_p_x, cell_p_y
        x1, y1 = cell_p_l_x, cell_p_l_y

        points = set()
        cells = set()

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        x, y = x0, y0

        sx = -1 if x0 > x1 else 1
        sy = -1 if y0 > y1 else 1

        if dx > dy:
            err = dx / 2.0
            while x != x1:
                cell = (x, y)
                cells.add(cell)
                point = (-R * x - self.origin.position.x, -R * y - self.origin.position.y)
                points.add(point)
                err -= dy
                if err < 0:
                    y += sy
                    err += dx
                x += sx
        else:
            err = dy / 2.0
            while y != y1:
                cell = (x, y)
                cells.add(cell)
                point = (-R * x - self.origin.position.x, -R * y - self.origin.position.y)
                points.add(point)
                err -= dx
                if err < 0:
                    x += sx
                    err += dy
                y += sy

        # add last point
        cell = (x1, y1)
        cells.add(cell)
        point = (-R * x1 - self.origin.position.x, -R * y1 - self.origin.position.y)
        points.add(point)

        return points, cells

    def scan_callback(self, msg, tb3_id):
        if not self.got_scan:
            self.got_scan = True
            angles_range = np.arange(msg.angle_min, msg.angle_max, msg.angle_increment)
            for i in range(0, len(angles_range)):
                self.angles.append(np.array([np.cos(angles_range[i]), np.sin(angles_range[i])]))
        if not self.graph_built:
            return

        max_range = msg.range_max
        R_z = u_tf.rot_z(self.yaw[tb3_id])

        rgbs = []
        points_lines = []
        points_to_be_removed = set()
        nodes_to_be_removed = set()
        nodes_to_be_added = set()
        points_to_be_added = set()
        candidate_point_segments = []
        candidate_node_segments = []
        R = self.resolution * self.increment
        for i in range(0, len(self.angles)):
            obj_detected = True
            if msg.ranges[i] == float('inf'):
                r = max_range
                rgbs.append([0, 1, 0])
                obj_detected = False
            else:
                r = msg.ranges[i]
                rgbs.append([1, 0, 0])
            pc = r * R_z @ self.angles[i] + self.p0[tb3_id]
            points_lines.append(pc)
            points_segment, cells_segment = self.generate_points_along_segment(self.p0[tb3_id], pc, R)
            if obj_detected:
                points_to_be_added = points_to_be_added.union(points_segment)
                nodes_to_be_added = nodes_to_be_added.union(cells_segment)
                c = self.find_vertex(pc)

                for dx, dy in self.directions:
                    p_neighbor = [pc[0] + dx, pc[1] + dy]
                    c_neighbor = self.find_vertex(p_neighbor)
                    points_to_be_removed.add(self.find_point_vertex(c_neighbor))
                    nodes_to_be_removed.add(c_neighbor)

                points_to_be_removed.add(self.find_point_vertex(c))
                nodes_to_be_removed.add((c[0], c[1]))
            else:
                candidate_point_segments.append(points_segment)
                candidate_node_segments.append(cells_segment)

        # The vertices occupied by the robots are never removed, including the vertex of the robot that
        # produced the scan: otherwise A* has no start vertex and the robot stays still.
        for tb3_neighbor in self.tb3s:
            if np.linalg.norm(np.array(self.p0[tb3_id]) - np.array(self.p0[tb3_neighbor - 1])) > max_range:
                pass
            vertices_neighbor = {self.find_vertex(self.p0[tb3_neighbor - 1])}
            points_neighbor = {(self.p0[tb3_neighbor - 1][0], self.p0[tb3_neighbor - 1][1])}
            for dx, dy in self.directions:
                c_neighbor = self.find_vertex([self.p0[tb3_neighbor - 1][0] + dx, self.p0[tb3_neighbor - 1][1] + dy])
                points_neighbor.add(self.find_point_vertex(c_neighbor))
                vertices_neighbor.add(c_neighbor)
            nodes_to_be_removed.difference_update(vertices_neighbor)
            points_to_be_removed.difference_update(points_neighbor)

        for i in range(0, len(candidate_node_segments)):
            nodes = set(candidate_node_segments[i])
            if nodes.isdisjoint(nodes_to_be_removed):
                points_to_be_added = points_to_be_added.union(set(candidate_point_segments[i]))
                nodes_to_be_added = nodes_to_be_added.union(nodes)

        nodes_to_be_added = nodes_to_be_added.difference(nodes_to_be_removed)
        points_to_be_added = points_to_be_added.difference(points_to_be_removed)
        for v in nodes_to_be_added:
            self.g.add_node(v[0], v[1])
        for v in nodes_to_be_removed:
            self.g.remove_existing_node(v)

        self.publish_vertices()
        self.publish_lidar_segments(self.p0[tb3_id], points_lines, rgbs, tb3_id + 1)
        self.publish_vertices_laser(points_to_be_removed, tb3_id)
        self.publish_vertices_laser(points_to_be_added, tb3_id, True)

    def receive_map(self, msg):
        if self.map_received:
            return

        self.width = msg.info.width
        self.height = msg.info.height
        magnitude = np.floor(np.log10(np.abs(msg.info.resolution)))
        factor = 10 ** (magnitude - 2)
        self.resolution = np.round(msg.info.resolution / factor) * factor
        self.origin = msg.info.origin
        arr = np.array(msg.data)

        inflate_radius_cell = int(self.inflate_radius / self.resolution)

        arr = np.flip(arr)
        mappa = arr.reshape(msg.info.width, msg.info.height, order='F')
        mappa = np.array(mappa, dtype='float64')
        binary_dilation(mappa, output=mappa, iterations=inflate_radius_cell)

        self.costmap = 100 * np.array(mappa, dtype=np.int8)
        self.map_received = True
        self.publish_global_costmap()

    def publish_global_costmap(self):
        occupancy_grid = OccupancyGrid()

        # Fill in the header
        occupancy_grid.header.stamp = self.stamp()
        occupancy_grid.header.frame_id = "map"

        # Define the map parameters
        occupancy_grid.info.width = self.width
        occupancy_grid.info.height = self.height
        occupancy_grid.info.resolution = float(self.resolution)
        occupancy_grid.info.origin = self.origin

        data = self.costmap.reshape(1, self.width * self.height, order='F')[0]
        occupancy_grid.data = np.flip(data).astype(int).tolist()

        self.costmap_pub.publish(occupancy_grid)

    def point_cloud(self, points):
        fields = [PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                  PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                  PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)]

        header = Header()
        header.frame_id = "map"
        header.stamp = self.stamp()

        points = np.array(points, dtype=np.float32).reshape(-1, 2)
        n_points = points.shape[0]
        zeros_col = np.zeros((n_points,))

        points = np.concatenate((points, zeros_col[:, None]), axis=1)

        pc2 = PointCloud2()
        pc2.header = header
        pc2.fields = fields
        pc2.height = 1
        pc2.width = n_points
        pc2.is_bigendian = False
        pc2.point_step = 12
        pc2.row_step = 12 * n_points
        pc2.is_dense = False
        pc2.data = points.astype(np.float32).tobytes()
        return pc2

    def publish_vertices(self):
        if self.width == 0:
            return

        with self.semaphore_graph:
            points = [self.find_point_vertex(k) for k in self.g.get_all_nodes()]

        self.graph_pub.publish(self.point_cloud(points))

    def publish_vertices_laser(self, points, tb3_id, add=False):
        if self.width == 0 or len(points) == 0:
            return

        pc2 = self.point_cloud(list(points))
        if add:
            self.add_vertex_pub[tb3_id].publish(pc2)
            return
        self.remove_vertex_pub[tb3_id].publish(pc2)

    def find_point_vertex(self, v):
        p0 = -self.resolution * self.increment * v[0] - self.origin.position.x
        p1 = -self.resolution * self.increment * v[1] - self.origin.position.y

        return p0, p1

    def find_closest_node(self, v):
        if self.g.size_nodes() == 0:
            return v

        with self.semaphore_graph:
            nodes = self.g.get_all_nodes()

        size = len(nodes)
        distances = np.zeros((size,))

        v = np.array([v[0], v[1]])
        for i in range(0, size):
            vc = np.array([nodes[i][0], nodes[i][1]])
            distances[i] = np.linalg.norm(vc - v)

        idx = np.argmin(distances)
        return nodes[idx]

    def publish_path(self, path_cells, tb3_id):
        if len(path_cells) < 1:
            return

        header = Header()
        header.frame_id = "map"
        header.stamp = self.stamp()

        path_msg = Path()
        path_msg.header = header

        for cell in path_cells:
            pose_stamped = PoseStamped()
            p = self.find_point_vertex(cell)
            pose_stamped.pose.position.x = float(p[0])
            pose_stamped.pose.position.y = float(p[1])
            pose_stamped.pose.position.z = 0.0
            path_msg.poses.append(pose_stamped)

        self.path_pub[tb3_id].publish(path_msg)

    def compute_offline_sets(self):
        if self.g.size_nodes() == 0:
            self.get_logger().debug('Empty graph: impossible to compute the sets!')
            return

        edges = EdgesList.Request()
        edges.edges = []
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

        self.semaphore_graph.acquire()
        rows, cols = self.g.grid.shape
        for i in range(rows):
            for j in range(cols):
                if self.g.grid[i][j] == 1:
                    for dx, dy in directions:
                        ni, nj = i + dx, j + dy
                        if 0 <= ni < rows and 0 <= nj < cols and self.g.grid[ni][nj] == 1:
                            edges.edges.append(Edge(vix=i, viy=j, vfx=ni, vfy=nj))
        self.semaphore_graph.release()

        self.set_computation_client.wait_for_service()
        self.set_computation_client.call(edges)
        self.get_logger().info('Sets computed!')

    def check_safe_space(self, idx):
        i_min = int(max(0, (idx[0] - 1) * self.increment))
        i_max = int(min(self.width - 1, (idx[0] + 1) * self.increment - 1))

        j_min = int(max(0, (idx[1] - 1) * self.increment))
        j_max = int(min(self.width - 1, (idx[1] + 1) * self.increment - 1))

        space_matrix = self.costmap[i_min:i_max, j_min:j_max]
        return np.sum(space_matrix) < 1

    def build_graph(self):
        if not self.map_received:
            self.get_logger().debug('Empty map: impossible to build the graph!')
            return

        self.get_logger().info('Constructing initial grid graph...')
        R_bar = self.increment
        self.g.grid = np.zeros((int(self.width / R_bar) + 1, int(self.height / R_bar) + 1), dtype=bool)

        for i in range(0, self.g.grid.shape[0]):
            for j in range(0, self.g.grid.shape[1]):
                self.g.grid[i, j] = self.check_safe_space((i, j))
        self.graph_built = True
        self.get_logger().info('Graph constructed!')

    def run(self):
        # rospy.Rate in ROS 1 never overlaps two iterations of the loop
        if self.running or not self.map_received:
            return
        self.running = True
        try:
            self.run_once()
        finally:
            self.running = False

    def run_once(self):
        for tb3_i in range(0, self.number_tb3s):
            if len(self.p0[tb3_i]) < 1:
                continue

            if not self.graph_built:
                v0 = self.find_vertex(self.p0[tb3_i])
                self.build_graph()
                self.publish_vertices()
                self.get_logger().info('Computing offline sets...')
                self.compute_offline_sets()
            else:
                v0 = self.find_vertex(self.p0[tb3_i])

            if len(self.goal[tb3_i]) > 0:
                vf = self.find_vertex(self.goal[tb3_i])
                pf = self.find_point_vertex(vf)

                self.goal[tb3_i][0] = pf[0]
                self.goal[tb3_i][1] = pf[1]

                if not self.g.node_exists(vf):
                    self.get_logger().warn('You send an unreachable goal, I\'m going to replace it with the nearest one!')
                    vf = self.find_closest_node(vf)
                    pf = self.find_point_vertex(vf)
                    self.goal[tb3_i][0] = pf[0]
                    self.goal[tb3_i][1] = pf[1]

                self.semaphore_graph.acquire()
                computed = False
                previous_path = self.shortest_paths[tb3_i]
                self.shortest_paths[tb3_i] = {}
                try:
                    self.shortest_paths[tb3_i] = self.g.a_star_with_constraints(v0, vf, self.shortest_paths,
                                                                                previous_path=previous_path)
                    computed = True
                except KeyError:
                    self.get_logger().warn(traceback.format_exc())
                    self.get_logger().warn('The new global path can\'t be computed!')
                self.semaphore_graph.release()

                if computed:
                    shortest_path = list(self.shortest_paths[tb3_i].keys())
                    self.publish_path(shortest_path, tb3_i)
                    self.get_logger().info('New global path computed!')

                if np.linalg.norm(np.array(self.p0[tb3_i]) - np.array(self.goal[tb3_i])) <= self.min_distance:
                    self.goal[tb3_i] = []


def main(args=None):
    rclpy.init(args=args)
    node = GlobalPlanner()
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
