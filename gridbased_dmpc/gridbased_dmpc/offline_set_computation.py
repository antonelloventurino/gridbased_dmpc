import rclpy
from rclpy.node import Node
import numpy as np
from scipy.linalg import sqrtm
import cvxpy as cp
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import OccupancyGrid
from gridbased_dmpc_interfaces.srv import EdgesList, OSCSList
from gridbased_dmpc_interfaces.action import OSCSTarget
from rclpy.action import ActionServer
import time


class OfflineSetComputation(Node):

    def __init__(self):
        super().__init__('offline_set_computation_node')

        # Declare parameters
        self.declare_parameter('increment', 12)
        self.declare_parameter('min_distance', 0.1)
        self.declare_parameter('Ts_robot', 0.1)
        self.declare_parameter('v_max', 0.22)
        self.declare_parameter('w_max', 2.84)
        self.declare_parameter('map_resolution', 0.05)

        # Initialize parameters
        increment = self.get_parameter('increment').get_parameter_value().integer_value
        self.Ts = self.get_parameter('Ts_robot').get_parameter_value().double_value
        self.min_distance = self.get_parameter('min_distance').get_parameter_value().double_value
        v_max = self.get_parameter('v_max').get_parameter_value().double_value
        w_max = self.get_parameter('w_max').get_parameter_value().double_value
        map_resolution = self.get_parameter('map_resolution').get_parameter_value().double_value

        self.b = increment * map_resolution
        self.R = np.identity(2)
        self.Q = np.identity(2)
        self.A = np.identity(2)
        self.B = self.Ts * np.identity(2)
        r_q = self.b * v_max * w_max / (np.sqrt(self.b**2 * w_max**2 + v_max**2))
        self.u_bounds_max = r_q
        self.diff = np.array([[0.0, 0.0, 0.0]]).T

        # Internal data
        self.pi_set_already_computed = {}
        self.oscs_already_computed = {}
        self.last_published_ids = {}

        # Publishers
        self.marker_pub = self.create_publisher(MarkerArray, 'ellipsoids', 10)

        # Subscribers
        self.create_subscription(OccupancyGrid, 'global_costmap', self.costmap_callback, 10)

        # Services
        self.create_service(EdgesList, 'set_computation_service', self.compute_offline_sets)
        self.create_service(OSCSList, 'oscs_service', self.send_oscs)

        # Action server
        self.oscs_action_server = ActionServer(
            self,
            OSCSTarget,
            'oscs_plot_service',
            execute_callback=self.plot_oscs
        )

        self.resolution = None
        self.origin = None

    def costmap_callback(self, msg):
        magnitude = np.floor(np.log10(np.abs(msg.info.resolution)))
        factor = 10 ** (magnitude - 2)
        self.resolution = np.round(msg.info.resolution / factor) * factor
        self.origin = msg.info.origin

    def compute_offline_sets(self, request, response):
        start_time = time.time()
        Qs = []

        for edge in request.edges:
            vi = (edge.vix, edge.viy)
            vf = (edge.vfx, edge.vfy)

            angle = np.arctan2(vf[1] - vi[1], vf[0] - vi[0])
            if angle not in self.pi_set_already_computed:
                self.diff = np.array([[vi[0] - vf[0]], [vi[1] - vf[1]]]) * self.resolution * self.b
                p_epsilon_R = np.array([[vi[0] - vf[0]], [vi[1] - vf[1]]]) * self.min_distance

                nx = self.A.shape[0]
                nu = self.B.shape[1]

                Q = cp.Variable((nx, nx))
                Y = cp.Variable((nu, nx))
                gamma = cp.Variable()

                constraints = [Q >> 0, cp.PSD(Q)]

                constraints.append(
                    cp.bmat([[Q, (self.A @ Q + self.B @ Y).T],
                             [self.A @ Q + self.B @ Y, Q]]) >> 0)

                constraints.append(
                    cp.bmat([[Q, (self.A @ Q + self.B @ Y).T, (sqrtm(self.Q) @ Q).T, (sqrtm(self.R) @ Y).T],
                             [self.A @ Q + self.B @ Y, Q, np.zeros((nx, nx)), np.zeros((nx, nu))],
                             [sqrtm(self.Q) @ Q, np.zeros((nx, nx)), gamma * np.identity(nx), np.zeros((nx, nu))],
                             [sqrtm(self.R) @ Y, np.zeros((nu, nx)), np.zeros((nu, nu)), gamma * np.identity(nu)]]) >> 0)

                Blk1 = np.hstack(([[1]], p_epsilon_R.T))
                Blk2 = cp.bmat([[p_epsilon_R, Q]])
                constraints.append(cp.bmat([[Blk1], [Blk2]]) >> 0)

                if np.isscalar(self.u_bounds_max):
                    constraints.append(cp.bmat([[self.u_bounds_max**2 * np.identity(nu), Y],
                                                [Y.T, Q]]) >> 0)

                opt_prob = cp.Problem(cp.Minimize(gamma), constraints)
                opt_prob.solve(solver=cp.SCS)

                Q = Q.value
                K = Y.value @ np.linalg.inv(Q)
                self.pi_set_already_computed[angle] = [K, Q]
                self.compute_one_step_controllable_sets(round(angle, 3), Q)

            else:
                _, Q = self.pi_set_already_computed[angle]

            Qs.append(Q)

        response.success = True
        self.get_logger().info(f'Sets constructed in {time.time() - start_time:.4f} seconds')
        return response

    def compute_one_step_controllable_sets(self, angle, current_Q):
        nx = self.A.shape[0]
        singular_values = np.linalg.svd(current_Q, compute_uv=False)
        radius = np.max(singular_values)

        self.oscs_already_computed[angle] = []
        while True:
            radius += self.Ts * self.u_bounds_max
            Q_shaping = np.identity(nx) * radius**2
            self.oscs_already_computed[angle].append(Q_shaping)
            if self.diff.T @ np.linalg.inv(Q_shaping) @ self.diff <= 1:
                break

    def send_oscs(self, request, response):
        oscs_list = []
        for angle, list_Q in self.oscs_already_computed.items():
            oscs = []
            for QQ in list_Q:
                oscs.append(QEllipse(Q=QQ.flatten().tolist()))
            oscs_list.append(OSCS(angle=round(angle, 3), oscs=oscs))

        response.n = len(self.oscs_already_computed)
        response.oscs = oscs_list
        return response

    def plot_oscs(self, goal_handle):
        goal = goal_handle.request
        angle = round(goal.angle, 3)
        n_ell = len(self.oscs_already_computed[angle])
        points = np.repeat([[goal.point.x, goal.point.y, goal.point.z]], n_ell, axis=0)
        Qs = self.oscs_already_computed[angle]

        self._plot_markers(Qs, points, tb3_id=goal.tb3_id, ns="oscs", scale=0.02)
        goal_handle.succeed(OSCSTarget.Result())

    def _plot_markers(self, Qs, points, alpha=0.5, red=0.86, green=0.86, blue=0.86, ns="pi", scale=0.03, tb3_id=None):
        marker_array = MarkerArray()
        for i, (Q, point) in enumerate(zip(Qs, points)):
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = ns
            marker.id = i
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = scale
            marker.color.a = alpha
            marker.color.r = red
            marker.color.g = green
            marker.color.b = blue

            theta = np.linspace(0, 2 * np.pi, 20)
            ellipse_points = np.column_stack((np.cos(theta), np.sin(theta))) @ sqrtm(Q)
            ellipse_points += point[:2]
            for x, y in ellipse_points:
                marker.points.append(Point(x=x, y=y, z=0.1))

            marker_array.markers.append(marker)

        self.marker_pub.publish(marker_array)


def main(args=None):
    rclpy.init(args=args)
    node = OfflineSetComputation()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

