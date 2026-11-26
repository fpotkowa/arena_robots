import code

import rclpy
from nltk import data
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import torch
import numpy as np


class PolicyNode(Node):
    def __init__(self):
        super().__init__('policy_node')

        #self.use_sim_time = True    #falsch?
        self.declare_parameter('use_sim_time', True)
        self.use_sim_time = self.get_parameter('use_sim_time').value
        self.declare_parameter('weights_path', '//home/f_potkowa@rob.cs.tu-bs.de/arena_ws/src/Arena/arena_robots/arena_robots/robots/g1/policy/motion.pt') #TODO: relative path
        self.weights_path = self.get_parameter('weights_path').value

        # Werte für Observations
        self.pelvis_angular_velocity = np.zeros(3)
        self.gravity_in_pelvis_frame = np.zeros(3)
        self.linear_x = np.zeros(1)
        self.linear_y = np.zeros(1)
        self.angular_z = np.zeros(1)
        self.leg_joint_pos = np.zeros(12, dtype=np.float32)
        self.leg_joint_vel = np.zeros(12, dtype=np.float32)

        self.previous_action = np.zeros(12)
        self.sine_of_gait_phase = np.zeros(1)
        self.cosine_of_gait_phase = np.zeros(1)

        # load policy
        self.get_logger().info(f"Loading policy from: {self.weights_path}")
        self.policy = torch.jit.load(self.weights_path)
        self.policy.eval()
        self.get_logger().info(f"Policy loaded successfully!")

        # Publisher für Gelenkposition
        self.joint_pub = self.create_publisher(
            Float64MultiArray,
            '/g1/joint_group_position_controller/command',  # input für Gelenkkontroller der in control.yaml definiert wird
            10
        )

        #Erstelle Subscriber für cmd_vel joint_states und imu/data

        self.cmd_vel_subscriber = self.create_subscription(
            Twist,
            'geometry_msgs/msg/Twist',
            self.cmd_vel_callback,
            10
        )

        self.joint_states_subscriber = self.create_subscription(
            JointState,
            "sensor_msgs/msg/JointState",
            self.joint_states_callback,
            10
        )

        self.imu_subscriber = self.create_subscription(
            imu/data,
            'sensor_msgs/msg/Imu',
            self.imu_callback,
            10
        )

        self.timer = self.create_timer(0.02,self.publish_command) #ruft publish_command mit 50 Hz Frequenz auf
        self.get_logger().info(f"Policy Node initialized!")

    def cmd_vel_callback(self, msg):
        self.linear_x = 2 * msg.linear.x
        self.linear_y = 2* msg.linear.y
        self.angular_z = 0.25 * msg.angular.z
        #pseudo code
        # self.sin = np.sin( zeit aus der sim) auf periode 0.8s sim time
        # self.cos =

    def joint_state_callback(self, msg: JointStates):
        if len(msg.position) != 12:
            self.get_logger().error(f"Joint States size mismatch: expected 12 got {len(msg.position)}")
            return
        self.leg_joint_pos [:] = msg.position
        self.leg_joint_vel [:] = 0.05 * msg.velocity

    def imu_callback(self, msg):
        self.pelvis_angular_velocity = 0.25 * msg.angular_velocity
        self.gravity_in_pelvis_frame = msg.linear_acceleration


    def publish_command(self):
        msg = Float64MultiArray()
        obs = torch.zeros(1,100) # Dummy Input, durch richtige Inputs ersetzen mittels subscriber auf joint_states & IMU

        with torch.no_grad():  #deaktiviert gradientenberechnung für inferenz
            action = self.policy(obs)  # action = Ausgabe der Policy => muss so viele Werte haben, wie der Roboter Gelenke hat

        joint_commands =action[0].numpy().tolist()
        msg.data = joint_commands

        self.joint_pub.publish(msg)
        # self.get_logger().debug(f"Sent joint commands: {joint_commands}")

def main(args=None):
    rclpy.init(args=args)
    policy_node = PolicyNode()
    rclpy.spin(policy_node)   # Prozess lebt, bis strg + C gedrückt wird
    policy_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()