#!/usr/bin/env python3
import threading

import cvxpy as cp
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

import gridbased_dmpc.transformations as u_tf
from gridbased_dmpc_interfaces.action import AngleTargetPoint
from gridbased_dmpc_interfaces.srv import OSCSList


class LocalGridBasedMPC(Node):

    def __init__(self):
        super().__init__('local_gb_mpc')
        self.declare_parameter('tb3_id', 1)
        self.declare_parameter('min_distance', 0.01)
        self.declare_parameter('Ts_robot', 0.5)
        self.declare_parameter('v_max', 0.26)
        self.declare_parameter('w_max', 1.82)
        self.declare_parameter('increment', 12)
        self.declare_parameter('map_resolution', 0.05)
        Ts = self.get_parameter('Ts_robot').value
        v_max = self.get_parameter('v_max').value
        w_max = self.get_parameter('w_max').value

        self.id = self.get_parameter('tb3_id').value
        self.angle = None
        self.A = np.identity(2)
        self.B = Ts * np.identity(2)
        self.b = self.get_parameter('increment').value * self.get_parameter('map_resolution').value
        self.n_x = self.A.shape[0]
        self.n_u = self.B.shape[1]
        self.u_prev = np.zeros((self.n_u, 1))
        self.min_distance = self.get_parameter('min_distance').value
        self.Hu = np.array([[-1 / v_max, 0], [1 / v_max, 0], [0, 1 / w_max], [0, -1 / w_max]])
        self.x0 = np.array([[0.0, 0.0, 0.0]]).T
        self.Ts = Ts  # [s]
        self.waypoint = np.zeros((self.n_x, 1))
        self.K = None
        self.to_compute = False
        self.oscs_already_computed = {}  # key = angle, values = [Q_0, Q_1, ..., Q_n]
        self.cb_group = ReentrantCallbackGroup()
        self.odom_sub = self.create_subscription(Odometry, "odom", self.get_odom, 10, callback_group=self.cb_group)
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 5)
        # SimpleActionServer in ROS 1: a new goal preempts the one being executed
        self._goal_lock = threading.Lock()
        self._goal_handle = None
        self._as = None

    def receive_oscs(self):
        # The service exists once the global planner has built the graph, i.e. after the first odometry of a
        # robot: with Gazebo Harmonic this can take longer than the 60 s timeout of the ROS 1 node
        oscs_service = self.create_client(OSCSList, '/oscs_service')
        while not oscs_service.wait_for_service(timeout_sec=10.0):
            self.get_logger().info('Waiting for /oscs_service...')
        future = oscs_service.call_async(OSCSList.Request())
        rclpy.spin_until_future_complete(self, future)
        res = future.result()
        for i in range(0, res.n):
            angle = round(res.oscs[i].angle, 3)
            self.oscs_already_computed[angle] = []
            for j in range(0, len(res.oscs[i].oscs)):
                self.oscs_already_computed[angle].append(
                    np.array(res.oscs[i].oscs[j].q_shape).reshape((self.n_x, self.n_x)))

    def start_action_server(self):
        self._as = ActionServer(self, AngleTargetPoint, 'local_gb_mpc',
                                execute_callback=self.goal_callback,
                                goal_callback=lambda _: GoalResponse.ACCEPT,
                                handle_accepted_callback=self.handle_accepted_callback,
                                cancel_callback=lambda _: CancelResponse.ACCEPT,
                                callback_group=self.cb_group)
        self.get_logger().info("TB3_" + str(self.id) + " Server On")

    def handle_accepted_callback(self, goal_handle):
        with self._goal_lock:
            if self._goal_handle is not None and self._goal_handle.is_active:
                self.get_logger().info('The goal has been cancelled/preempted')
                self._goal_handle.abort()
            self._goal_handle = goal_handle
        goal_handle.execute()

    def get_odom(self, msg):
        self.x0[0, 0] = msg.pose.pose.position.x
        self.x0[1, 0] = msg.pose.pose.position.y
        self.x0[2, 0] = u_tf.quaternion_to_yaw(msg.pose.pose.orientation)

    def get_current_one_step_controllable_set(self):
        idx = 0
        xT = self.x0[0:2, [0]].T - self.waypoint[0:2, [0]].T
        x = self.x0[0:2, [0]] - self.waypoint[0:2, [0]]

        for i in range(0, len(self.oscs_already_computed[self.angle])):
            if xT @ np.linalg.inv(self.oscs_already_computed[self.angle][i][0:self.n_x, 0:self.n_x]) @ x <= 1:
                idx = i
                break

        return idx

    def compute_online_control_law(self):
        theta = self.x0[2, 0]

        U = cp.Variable(shape=(self.n_u, 1))
        gamma = cp.Variable(shape=(1, 1))
        idx_Q = self.get_current_one_step_controllable_set()
        Q11 = self.oscs_already_computed[self.angle][idx_Q][0:self.n_x, 0:self.n_x]

        T_FL = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta) / self.b, np.cos(theta) / self.b]])
        H_theta = self.Hu @ T_FL

        matrix1 = cp.bmat(H_theta @ U[:, [0]])
        x = self.A @ self.x0[0:2, [0]] + self.B @ U[:, [0]] - self.waypoint[0:2, [0]]

        matrix2 = cp.bmat([[gamma, x.T], [x, Q11]])

        constraints = [gamma >= np.finfo(np.float32).eps, gamma <= 1, matrix1 <= np.ones((self.n_u * 2, 1)),
                       matrix2 >> 0]

        opt_prob = cp.Problem(cp.Minimize(gamma), constraints)
        opt_prob.solve(verbose=False, solver=cp.SCS)

        u = U[0:self.n_u, 0].value
        if u is None:
            self.get_logger().warn("u is None")
            u = 0 * self.u_prev
        else:
            self.u_prev = u
        return T_FL @ u

    def compute_control_input(self):
        if not self.to_compute:
            return [0, 0]

        theta = self.x0[2, 0]
        T_FL = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta) / self.b, np.cos(theta) / self.b]])
        diff = np.array([[self.x0[0, 0] - self.waypoint[0, 0]], [self.x0[1, 0] - self.waypoint[1, 0]]])
        u = T_FL @ self.K @ diff

        return u

    def goal_callback(self, goal_handle):
        goal = goal_handle.request
        self.to_compute = True

        sampling_frequency = self.create_rate(1 / self.Ts)

        self.waypoint[0, 0] = goal.waypoint.x
        self.waypoint[1, 0] = goal.waypoint.y

        self.angle = round(goal.angle, 3)
        twist = Twist()
        feedback = AngleTargetPoint.Feedback()
        try:
            while np.linalg.norm(self.x0[0:2] - self.waypoint[0:2, [0]]) > self.min_distance:
                if not goal_handle.is_active:
                    # preempted by a newer goal
                    return AngleTargetPoint.Result()
                if goal_handle.is_cancel_requested:
                    self.get_logger().info('The goal has been cancelled/preempted')
                    goal_handle.canceled()
                    return AngleTargetPoint.Result()

                distance = np.linalg.norm(self.x0[0:2] - self.waypoint[0:2, [0]])
                feedback.state = "Distance from goal = %s" % distance
                goal_handle.publish_feedback(feedback)

                u = self.compute_online_control_law()
                twist.linear.x = float(u[0])
                twist.angular.z = float(u[1])
                self.cmd_pub.publish(twist)

                sampling_frequency.sleep()
        finally:
            self.destroy_rate(sampling_frequency)

        distance = np.linalg.norm(self.x0[0:2] - self.waypoint[0:2, [0]])
        feedback.state = "Last distance from goal = %s" % distance
        goal_handle.publish_feedback(feedback)

        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.cmd_pub.publish(twist)
        self.to_compute = False
        with self._goal_lock:
            if goal_handle.is_active:
                goal_handle.succeed()
        result = AngleTargetPoint.Result()
        result.result = "0"
        return result


def main(args=None):
    rclpy.init(args=args)
    node = LocalGridBasedMPC()
    try:
        node.receive_oscs()
        node.start_action_server()
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
