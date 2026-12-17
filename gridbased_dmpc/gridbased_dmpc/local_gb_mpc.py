import rclpy
from rclpy.node import Node
import numpy as np
import cvxpy as cp
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry
from gridbased_dmpc_interfaces.action import AngleTargetPoint
from gridbased_dmpc_interfaces.srv import OSCSList
from rclpy.action import ActionServer, CancelResponse, GoalResponse
import gridbased_dmpc.transformations as u_tf


class LocalGridBasedMPC(Node):

    def __init__(self):
        super().__init__('local_gb_mpc')

        # Declare parameters
        self.declare_parameter('tb3_id', 0)
        self.declare_parameter('min_distance', 0.1)
        self.declare_parameter('Ts_robot', 0.1)
        self.declare_parameter('v_max', 0.22)
        self.declare_parameter('w_max', 2.84)
        self.declare_parameter('increment', 12)
        self.declare_parameter('map_resolution', 0.05)

        # Initialize parameters
        self.id = self.get_parameter('tb3_id').get_parameter_value().integer_value
        self.min_distance = self.get_parameter('min_distance').get_parameter_value().double_value
        self.Ts = self.get_parameter('Ts_robot').get_parameter_value().double_value
        v_max = self.get_parameter('v_max').get_parameter_value().double_value
        w_max = self.get_parameter('w_max').get_parameter_value().double_value
        increment = self.get_parameter('increment').get_parameter_value().integer_value
        map_resolution = self.get_parameter('map_resolution').get_parameter_value().double_value

        # Model initialization
        self.b = increment * map_resolution
        self.Hu = np.array([[-1 / v_max, 0], [1 / v_max, 0], [0, 1 / w_max], [0, -1 / w_max]])
        self.A = np.identity(2)
        self.B = self.Ts * np.identity(2)
        self.u_prev = np.zeros((2, 1))
        self.x0 = np.array([[0.0, 0.0, 0.0]]).T
        self.waypoint = np.zeros((3, 1))
        self.angle = None
        self.to_compute = False
        self.oscs_already_computed = {}

        # Action server
        self._action_server = ActionServer(
            self,
            AngleTargetPoint,
            'angle_target_point',
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback
        )

        # Publishers and subscribers
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.create_subscription(Odometry, 'odom', self.get_odom, 10)

        # Call the service to retrieve OSCS
        oscs_service_client = self.create_client(OSCSList, 'oscs_service')
        while not oscs_service_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for oscs_service...')
        request = OSCSList.Request()
        response = oscs_service_client.call(request)
        self.parse_osc_service_response(response)

        self.get_logger().info(f"TB3_{self.id} Server On")

    def parse_osc_service_response(self, response):
        for i in range(response.n):
            angle = round(response.oscs[i].angle, 3)
            self.oscs_already_computed[angle] = [
                np.array(osc.Q).reshape((3, 3)) for osc in response.oscs[i].oscs
            ]

    def get_odom(self, msg):
        self.x0[0, 0] = msg.pose.pose.position.x
        self.x0[1, 0] = msg.pose.pose.position.y
        self.x0[2, 0] = u_tf.quaternion_to_yaw(msg.pose.pose.orientation)

    def compute_online_control_law(self):
        theta = self.x0[2, 0]
        U = cp.Variable(shape=(2, 1))
        gamma = cp.Variable(shape=(1, 1))
        idx_Q = self.get_current_one_step_controllable_set()
        Q11 = self.oscs_already_computed[self.angle][idx_Q][:2, :2]

        T_FL = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta) / self.b, np.cos(theta) / self.b]])
        H_theta = self.Hu @ T_FL

        x = self.A @ self.x0[:2, [0]] + self.B @ U[:, [0]] - self.waypoint[:2, [0]]
        constraints = [
            gamma >= np.finfo(np.float32).eps,
            gamma <= 1,
            H_theta @ U[:, [0]] <= np.ones((self.Hu.shape[0], 1)),
            cp.bmat([[gamma, x.T], [x, Q11]]) >> 0
        ]

        opt_prob = cp.Problem(cp.Minimize(gamma), constraints)
        opt_prob.solve(verbose=False)

        u = U.value
        if u is None:
            self.get_logger().warn("Control input is None, reverting to previous input.")
            u = self.u_prev
        else:
            self.u_prev = u
        return T_FL @ u

    def execute_callback(self, goal_handle):
        self.get_logger().info('Executing goal...')
        self.to_compute = True

        self.waypoint[0, 0] = goal_handle.request.waypoint.x
        self.waypoint[1, 0] = goal_handle.request.waypoint.y
        self.angle = round(goal_handle.request.angle, 3)
        twist = Twist()

        while np.linalg.norm(self.x0[:2] - self.waypoint[:2, [0]]) > self.min_distance:
            if goal_handle.is_cancel_requested:
                self.get_logger().info('Goal canceled.')
                goal_handle.canceled()
                return AngleTargetPoint.Result()

            u = self.compute_online_control_law()
            twist.linear.x = u[0]
            twist.angular.z = u[1]
            self.cmd_pub.publish(twist)
            self.get_clock().sleep_for(rclpy.duration.Duration(seconds=self.Ts))

        twist.linear.x = 0
        twist.angular.z = 0
        self.cmd_pub.publish(twist)
        goal_handle.succeed()
        return AngleTargetPoint.Result()

    def goal_callback(self, goal_request):
        self.get_logger().info('Goal request received.')
        return GoalResponse.ACCEPT

    def cancel_callback(self, goal_handle):
        self.get_logger().info('Cancel request received.')
        return CancelResponse.ACCEPT


def main(args=None):
    rclpy.init(args=args)
    node = LocalGridBasedMPC()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

