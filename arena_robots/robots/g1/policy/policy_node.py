import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import torch


class PolicyNode(Node):
    def __init__(self):
        super().__init__('policy_node')

        #self.use_sim_time = True    #falsch?
        self.declare_parameter('use_sim_time', True)
        self.use_sim_time = self.get_parameter('use_sim_time').value
        self.declare_parameter('weights_path', '//home/f_potkowa@rob.cs.tu-bs.de/arena_ws/src/Arena/arena_robots/arena_robots/robots/g1/policy/motion.pt')
        self.weights_path = self.get_parameter('weights_path').value

        # load policy
        self.get_logger().info(f"Loading policy from: {self.weights_path}")
        self.policy = torch.load(self.weights_path,map_location=torch.device('cpu')) #oder GPU?
        self.policy.eval()

        # Publisher für Gelenkposition
        self.joint_pub = self.create_publisher(
            Float64MultiArray,
            '/g1/joint_group_position_controller/command',  # input für Gelenkkontroller der in control.yaml definiert wird
            10  # Queue Größe
        )

        self.timer = self.create_timer(0.02,self.publish_command) #ruft publish_command mit 50 Hz Frequenz auf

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