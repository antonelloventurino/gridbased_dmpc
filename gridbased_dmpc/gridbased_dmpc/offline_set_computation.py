#!/usr/bin/env python3
import time

import cvxpy as cp
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.linalg import sqrtm
from visualization_msgs.msg import Marker, MarkerArray

from gridbased_dmpc_interfaces.action import OSCSTarget
from gridbased_dmpc_interfaces.msg import OSCS, QEllipse
from gridbased_dmpc_interfaces.srv import EdgesList, OSCSList

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


class OfflineSetComputation(Node):

    def __init__(self):
        super().__init__('offline_set_computation_node')
        self.declare_parameter('increment', 12)
        self.declare_parameter('map_resolution', 0.05)
        self.declare_parameter('min_distance', 0.01)
        self.declare_parameter('Ts_robot', 0.5)
        self.declare_parameter('v_max', 0.26)
        self.declare_parameter('w_max', 1.82)
        increment = self.get_parameter('increment').value
        Ts = self.get_parameter('Ts_robot').value
        min_distance = self.get_parameter('min_distance').value
        v_max = self.get_parameter('v_max').value
        w_max = self.get_parameter('w_max').value
        b = increment * self.get_parameter('map_resolution').value
        r_q = b * v_max * w_max / (np.sqrt(b ** 2 * w_max ** 2 + v_max ** 2))

        self.increment = increment
        self.min_distance = min_distance
        self.b = b
        self.A = np.identity(2)
        self.B = Ts * np.identity(2)
        self.R = np.identity(2)
        self.Q = np.identity(2)
        self.u_bounds_max = r_q
        self.x_bounds_max = None
        self.Ts = Ts  # [s]
        self.diff = np.array([[0.0, 0.0, 0.0]]).T
        self.mpc_computed = False
        self.K = None
        self.pi_set_already_computed = {}  # key = angle, values = [K, Q]
        self.oscs_already_computed = {}  # key = angle, values = [Q_0, Q_1, ..., Q_n]
        self.last_published_ids = {}  # key = namespace, values = [id_0, id_1, ..., id_n]
        self.cb_group = ReentrantCallbackGroup()
        self.marker_pub = self.create_publisher(MarkerArray, 'ellipsoids', 10)
        self.resolution = None
        self.origin = None
        self.oscs_service = None
        self.create_subscription(OccupancyGrid, "global_costmap", self.costmap_callback, LATCHED,
                                 callback_group=self.cb_group)
        self.create_service(EdgesList, 'set_computation_service', self.compute_offline_sets,
                            callback_group=self.cb_group)
        self._as_oscs = ActionServer(self, OSCSTarget, 'oscs_plot_service', execute_callback=self.plot_oscs,
                                     callback_group=self.cb_group)

    def _plot_markers(self, Qs, points, alpha=0.5, red=0.86, green=0.86, blue=0.86, ns="pi", scale=0.03, tb3_id=None):
        namespace = ns
        if tb3_id is not None:
            namespace += "_" + str(tb3_id)
        if namespace in self.last_published_ids.keys():
            marker_array = MarkerArray()
            for i in range(0, len(self.last_published_ids[namespace])):
                marker = Marker()
                marker.id = self.last_published_ids[namespace][i]
                marker.ns = namespace
                marker.action = Marker.DELETE
                marker_array.markers.append(marker)
            self.marker_pub.publish(marker_array)

        self.last_published_ids[namespace] = []

        marker_array = MarkerArray()
        transition = np.linspace(0, 1, points.shape[0])
        colors = np.zeros((points.shape[0], 3))
        colors[:, 0] = transition
        colors[:, 1] = 0.0
        colors[:, 2] = 1.0

        for i in range(0, points.shape[0]):
            self.last_published_ids[namespace].append(i)

            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = namespace
            marker.id = i

            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = scale
            marker.color.a = alpha
            if ns == "oscs":
                marker.color.r = float(colors[i, 0])
                marker.color.g = float(colors[i, 1])
                marker.color.b = float(colors[i, 2])
            else:
                marker.color.r = red
                if tb3_id == 1:
                    marker.color.r = 1.0
                else:
                    marker.color.r = 0.0

                marker.color.b = blue
                if tb3_id == 2:
                    marker.color.b = 1.0
                else:
                    marker.color.b = 0.0

                marker.color.g = green

            num_points = 20
            theta = np.linspace(0, 2 * np.pi, num_points)
            ellipse_points = np.column_stack((np.cos(theta), np.sin(theta)))
            ellipse_points = np.dot(ellipse_points, np.real(sqrtm(Qs[i])))
            ellipse_points = np.column_stack((ellipse_points[:, 0] + points[i, 0], ellipse_points[:, 1] + points[i, 1]))

            for point in ellipse_points:
                marker.points.append(Point(x=float(point[0]), y=float(point[1]), z=0.1))
            marker_array.markers.append(marker)

        self.marker_pub.publish(marker_array)

    def costmap_callback(self, msg):
        magnitude = np.floor(np.log10(np.abs(msg.info.resolution)))
        factor = 10 ** (magnitude - 2)
        self.resolution = np.round(msg.info.resolution / factor) * factor
        self.origin = msg.info.origin

    def plot_oscs(self, goal_handle):
        req = goal_handle.request
        angle = round(req.angle, 3)
        n_ell = len(self.oscs_already_computed[angle])
        p = np.repeat(np.array([[req.point.x, req.point.y, req.point.z]]), n_ell, axis=0)

        Qs = []
        for i in range(0, n_ell):
            Qs.append(self.oscs_already_computed[angle][i])

        self._plot_markers(Qs, p, tb3_id=req.tb3_id, ns="oscs", scale=0.02)
        goal_handle.succeed()
        result = OSCSTarget.Result()
        result.done = True
        return result

    @staticmethod
    def get_ellipsoidal_constraints(QQ, P):
        n_p = P.shape[0]
        rank_P = np.linalg.matrix_rank(P)
        _, Sigma, Vt = np.linalg.svd(P)

        Sigma_matrix = np.diag(Sigma[0:rank_P])
        selector_matrix = np.block([np.identity(rank_P), np.zeros((rank_P, n_p - rank_P))])

        return cp.bmat(selector_matrix @ Vt.T @ QQ @ Vt @ selector_matrix.T) << np.linalg.inv(Sigma_matrix)

    def compute_one_step_controllable_sets(self, angle, current_Q):
        nx = self.A.shape[0]

        singular_values = np.linalg.svd(current_Q, compute_uv=False)
        radius = np.max(singular_values)

        self.oscs_already_computed[angle] = []
        idx = 0
        while True:
            radius = radius + self.Ts * self.u_bounds_max
            Q_shaping = np.identity(nx) * radius ** 2

            idx += 1
            self.oscs_already_computed[angle].append(Q_shaping)
            if self.diff.T @ np.linalg.inv(Q_shaping) @ self.diff <= 1:
                break

    def send_oscs(self, _, response):
        oscs_list = []
        for angle, list_Q in self.oscs_already_computed.items():
            oscs = OSCS()
            oscs.angle = float(round(angle, 3))
            oscs.oscs = []
            for QQ in list_Q:
                oscs.oscs.append(QEllipse(q_shape=QQ.flatten().astype(float).tolist()))
            oscs_list.append(oscs)

        response.n = len(self.oscs_already_computed)
        response.oscs = oscs_list
        return response

    def compute_offline_sets(self, req, response):
        start_time = time.time()
        Qs = []
        for i in range(0, len(req.edges)):
            vi = (req.edges[i].vix, req.edges[i].viy)
            vf = (req.edges[i].vfx, req.edges[i].vfy)

            angle = np.arctan2(vf[1] - vi[1], vf[0] - vi[0])
            if angle not in self.pi_set_already_computed:
                self.diff = np.array([[vi[0] - vf[0]], [vi[1] - vf[1]]]) * self.resolution * self.increment * 1.5
                # R_epsilon equal to min_distance
                p_epsilon_R = np.array([[vi[0] - vf[0]], [vi[1] - vf[1]]]) * self.min_distance

                nx = self.A.shape[0]
                nu = self.B.shape[1]

                Q = cp.Variable((nx, nx))
                Y = cp.Variable((nu, nx))
                gamma = cp.Variable()

                constraints = [Q >> 0, cp.PSD(Q)]

                zeros_nx = np.zeros((nx, nx))
                zeros_nx_nu = np.zeros((nx, nu))
                zeros_nu_nx = zeros_nx_nu.T

                constraints.append(cp.bmat([[Q, (self.A @ Q + self.B @ Y).T],
                                            [self.A @ Q + self.B @ Y, Q]]) >> 0)

                constraints.append(
                    cp.bmat([[Q, (self.A @ Q + self.B @ Y).T, (sqrtm(self.Q) @ Q).T, (sqrtm(self.R) @ Y).T],
                             [self.A @ Q + self.B @ Y, Q, zeros_nx, zeros_nx_nu],
                             [sqrtm(self.Q) @ Q, zeros_nx, gamma * np.identity(nx), zeros_nx_nu],
                             [sqrtm(self.R) @ Y, zeros_nu_nx, zeros_nu_nx, gamma * np.identity(nu)]]) >> 0)

                Blk1 = np.hstack(([[1]], p_epsilon_R.T))
                Blk2 = cp.bmat([[p_epsilon_R, Q]])

                constraints.append(cp.bmat([[Blk1], [Blk2]]) >> 0)

                if np.size(self.u_bounds_max) == 1:
                    constraints.append(cp.bmat([[self.u_bounds_max ** 2 * np.identity(nu), Y],
                                                [Y.T, Q]]) >> 0)
                else:
                    U = cp.diag(cp.Variable((nu, 1)))
                    constraints.append(cp.bmat([[U, Y],
                                                [Y.T, Q]]) >> 0)
                    for j in range(0, nu):
                        constraints.append(U[j, j] <= self.u_bounds_max[j] * self.u_bounds_max[j])

                # create optimization problem
                opt_prob = cp.Problem(cp.Minimize(gamma), constraints)

                # solve optimization problem
                opt_prob.solve(verbose=False, solver=cp.SCS)

                Q = Q.value
                K = Y.value @ np.linalg.inv(Q)
                self.pi_set_already_computed[angle] = [K, Q]
                self.get_logger().debug("A PI set computed")
                self.compute_one_step_controllable_sets(round(angle, 3), Q)

            else:
                [_, Q] = self.pi_set_already_computed[angle]
            Qs.append(Q)
        end_time = time.time() - start_time
        self.get_logger().info('Sets constructed in t = %.4f sec' % end_time)

        # In ROS 1 the service "oscs_service" is advertised once the sets exist
        if self.oscs_service is None:
            self.oscs_service = self.create_service(OSCSList, "/oscs_service", self.send_oscs,
                                                    callback_group=self.cb_group)

        response.done = True
        return response


def main(args=None):
    rclpy.init(args=args)
    node = OfflineSetComputation()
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
