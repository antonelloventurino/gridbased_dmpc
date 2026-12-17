import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
import numpy as np


class FakeScheduler(Node):

    def __init__(self, number_tb3s):
        super().__init__('scheduler_node')
        self.number_tb3s = number_tb3s
        self.p0 = {i: [] for i in range(number_tb3s)}
        self.goal_pub = []
        self.goals = {i: {} for i in range(number_tb3s)}
        self.last_goals = {i: [] for i in range(number_tb3s)}
        self.goals[0] = {18: [-1.5, -9.5], 100: [8.0, -8.0], 180: [-4.5, 11.0]}
        self.goals[1] = {18: [8.0, -8.0], 110: [-4.5, 11.0], 234: [-1.5, -9.5]}
        self.goals[2] = {18: [-4.5, 11.0], 90: [-1.5, -9.5], 240: [8.0, -8.0]}

        for i in range(1, number_tb3s + 1):
            self.create_subscription(Odometry, f"/tb3_{i}/odom", lambda msg, i=i-1: self.odom_callback(msg, i), 10)
            self.create_subscription(Path, f"/tb3_{i}/global_planner/path", lambda msg, i=i-1: self.path_callback(msg, i), 10)
            self.goal_pub.append(self.create_publisher(PoseStamped, f"/tb3_{i}/goal", 10))

    def path_callback(self, msg, tb3_id):
        if msg.poses:
            self.last_goals[tb3_id] = [msg.poses[-1].pose.position.x, msg.poses[-1].pose.position.y]

    def send_goal(self, p, tb3_id):
        goal = PoseStamped()
        goal.pose.position.x = p[0]
        goal.pose.position.y = p[1]
        self.goal_pub[tb3_id].publish(goal)

    def odom_callback(self, msg, tb3_id):
        self.p0[tb3_id] = [msg.pose.pose.position.x, msg.pose.pose.position.y]

    def run(self):
        now = self.get_clock().now().to_msg()
        for tb3_id in range(self.number_tb3s):
            times = list(self.goals[tb3_id].keys())
            if len(times) < 1:
                continue
            if now.sec >= times[0]:
                self.send_goal(self.goals[tb3_id][times[0]], tb3_id)
                del self.goals[tb3_id][times[0]]


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node('scheduler_node')
    fs_scheduler = node.declare_parameter('fs_scheduler', 1.0).get_parameter_value().double_value
    number_tb3s = node.declare_parameter('number_tb3s', 3).get_parameter_value().integer_value
    scheduler = FakeScheduler(number_tb3s)

    rate = scheduler.create_rate(fs_scheduler)

    try:
        while rclpy.ok():
            scheduler.run()
            rclpy.spin_once(scheduler, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        scheduler.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

