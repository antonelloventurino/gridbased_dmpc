#!/usr/bin/env python3

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node


class FakeScheduler(Node):

    def __init__(self):
        super().__init__('scheduler_node')
        self.declare_parameter('number_tb3s', 3)
        self.declare_parameter('fs_scheduler', 0.5)
        number_tb3s = self.get_parameter('number_tb3s').value
        fs_scheduler = self.get_parameter('fs_scheduler').value

        self.number_tb3s = number_tb3s
        self.data_saved = False
        self.p0 = {i: [] for i in range(0, number_tb3s)}
        self.goal_pub = []
        self.goals = {i: {} for i in range(0, number_tb3s)}
        self.last_goals = {i: [] for i in range(0, number_tb3s)}
        self.goals[0] = {18: [-1.5, -9.5], 100: [8.0, -8.0], 180: [-4.5, 11.0]}
        self.goals[1] = {18: [8.0, -8.0], 110: [-4.5, 11.0], 234: [-1.5, -9.5]}
        self.goals[2] = {18: [-4.5, 11.0], 90: [-1.5, -9.5], 240: [8.0, -8.0]}

        for i in range(1, number_tb3s + 1):
            self.create_subscription(Odometry, "/tb3_" + str(i) + "/odom",
                                     lambda msg, k=i - 1: self.odom_callback(msg, k), 10)
            self.create_subscription(Path, "/tb3_" + str(i) + "/global_planner/path",
                                     lambda msg, k=i - 1: self.path_callback(msg, k), 10)
            self.goal_pub.append(self.create_publisher(PoseStamped, "/tb3_" + str(i) + "/goal", 2))

        self.timer = self.create_timer(1.0 / fs_scheduler, self.run)

    def path_callback(self, msg, tb3_id):
        self.last_goals[tb3_id] = [msg.poses[-1].pose.position.x, msg.poses[-1].pose.position.y]

    def send_goal(self, p, tb3_id):
        goal = PoseStamped()
        goal.pose.position.x = p[0]
        goal.pose.position.y = p[1]

        self.goal_pub[tb3_id].publish(goal)

    def odom_callback(self, msg, tb3_id):
        self.p0[tb3_id] = [msg.pose.pose.position.x, msg.pose.pose.position.y]

    def run(self):
        secs, _ = self.get_clock().now().seconds_nanoseconds()
        for tb3_id in range(0, self.number_tb3s):
            times = list(self.goals[tb3_id].keys())
            if len(times) < 1:
                continue
            if secs >= times[0]:
                self.send_goal(self.goals[tb3_id][times[0]], tb3_id)
                del self.goals[tb3_id][times[0]]


def main(args=None):
    rclpy.init(args=args)
    node = FakeScheduler()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
