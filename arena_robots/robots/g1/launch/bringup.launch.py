"""G1 bringup: bipedal balance policy sidecar (cmd_vel -> leg joints).

Included by `RobotManager._launch_robot` once per robot spawn, inside the
already-pushed robot namespace, gated on this file's presence. It runs the
pretrained unitree_rl_gym policy node, which
consumes the arena `cmd_vel` (Twist) and streams leg joint positions to the
`leg_position_controller` brought up from `control.yaml`.
"""

import os

from ament_index_python.packages import get_package_share_directory
from arena_rclpy_mixins.launch_argument import LaunchArgument
from launch import LaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    robot_share = get_package_share_directory('arena_robots')
    g1_dir = os.path.join(robot_share, 'robots', 'g1')
    weights_path = os.path.join(g1_dir, 'policy', 'motion.pt')

    declare_base_frame = LaunchArgument('base_frame', default_value='base', description='Base link frame.')
    declare_use_sim_time = LaunchArgument('use_sim_time', default_value='true', description='Use the sim clock.')

    policy_node = Node(
        package='arena_robots',
        executable='policy_node.py',
        output='screen',
        parameters=[
            {'use_sim_time': LaunchConfiguration('use_sim_time')},
            {'weights_path': weights_path},
        ],
    )

    return LaunchDescription(
        [
            declare_base_frame,
            declare_use_sim_time,
            policy_node,
        ]
    )
