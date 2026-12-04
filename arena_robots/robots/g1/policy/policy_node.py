#!/usr/bin/env python3
"""G1 bipedal balance: run the pretrained unitree_rl_gym policy (motion.pt).

Subscribes to cmd_vel, joint_states and imu/data inside the robot namespace,
builds the 47-element observation, runs the policy at 50 Hz on sim time and
publishes 12 leg joint positions to leg_position_controller/commands.
"""

import asyncio
import math
import os

import numpy as np
import torch
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray

from arena_robots.lockstep_beat import LockstepBeat
from arena_rclpy_mixins import ArenaMixinNode

# Policy joint order: left leg then right leg, each:
# hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll
LEG_JOINTS = [
    'left_hip_pitch_joint',
    'left_hip_roll_joint',
    'left_hip_yaw_joint',
    'left_knee_joint',
    'left_ankle_pitch_joint',
    'left_ankle_roll_joint',
    'right_hip_pitch_joint',
    'right_hip_roll_joint',
    'right_hip_yaw_joint',
    'right_knee_joint',
    'right_ankle_pitch_joint',
    'right_ankle_roll_joint',
]

# Policy default standing angles (same as the URDF initial_value per leg).
DEFAULT_ANGLES = np.concatenate([
    np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0]),
    np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0]),
])

# cmd_vel scaling into the observation.
CMD_VEL_SCALE = np.array([2.0, 2.0, 0.25])
# cmd_vel clamp, from g1/caps/mobile.yaml: planar.velocity.
CMD_VEL_LIMITS = np.array([
    [-0.5, 0.5],   # linear.x
    [-0.15, 0.15],  # linear.y
    [-1.0, 1.0],   # angular.z
])
CMD_VEL_TIMEOUT_S = 0.5  # caps planar.timeout: older commands count as zero.

POLICY_HZ = 50.0
POLICY_PERIOD = 1.0 / POLICY_HZ
GAIT_PERIOD_S = 0.8
# A tick delta beyond this means the sim clock stood still or jumped
# (episode reset + teleport): reset the gait phase and the previous action.
MAX_DT_S = 0.25

# Gravity direction in the world frame, unit norm; rotated into the pelvis
# frame by the inverse IMU rotation (go1/champ convention).
WORLD_DOWN = np.array([0.0, 0.0, -1.0])
ZERO_CMD = np.zeros(3)


def quat_to_rotmat(q) -> np.ndarray:
    """Body->world rotation matrix from an orientation quaternion (x,y,z,w)."""
    x, y, z, w = q.x, q.y, q.z, q.w
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-6:
        return np.eye(3)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ])


class PolicyNode(ArenaMixinNode):
    def __init__(self) -> None:
        super().__init__('policy_node')

        # Observation logging configuration.
        self.declare_parameter('obs_log_path', '/opt/arena_ws/src/g1_obs_log.csv')
        self.declare_parameter('obs_log_interval', 10.0)
        self.obs_log_path = self.get_parameter('obs_log_path').value
        self.obs_log_interval = self.get_parameter('obs_log_interval').value

        # Observation logging state.
        self._last_obs_log_time = None
        self._obs_log_fh = None

        self.declare_parameter(
            'weights_path',
            os.path.join(os.path.dirname(os.path.abspath(__file__)), 'motion.pt'),
        )
        self.weights_path = self.get_parameter('weights_path').value

        # Observation state (raw values; the policy's scaling happens in _tick).
        self.pelvis_ang_vel = np.zeros(3)
        self.gravity_in_pelvis = np.array([0.0, 0.0, -1.0])
        self.cmd_vel_cmd = np.zeros(3)
        self._cmd_vel_time = None
        self.leg_joint_pos = np.zeros(12)
        self.leg_joint_vel = np.zeros(12)
        self._leg_joint_idx: list[int] | None = None
        self.previous_action = np.zeros(12)
        self._gait_phase = 0.0
        self._got_joint_states = False

        # Policy.
        self.get_logger().info(f"Loading policy from: {self.weights_path}")
        self.policy = torch.jit.load(self.weights_path)
        self.policy.eval()
        self.get_logger().info('Policy loaded successfully!')

        self.joint_pub = self.create_publisher(
            Float64MultiArray, 'leg_position_controller/commands', 10)

        self.create_subscription(Twist, 'cmd_vel', self._cmd_vel_callback, 10)
        self.create_subscription(JointState, 'joint_states', self._joint_states_callback, 10)
        self.create_subscription(Imu, 'imu/data', self._imu_callback, 10)

        # Lockstep: the sim waits for each action (grace_s=None: silence holds the sim).
        self._beat = LockstepBeat(self, 'locomotion', grace_s=None, sleep=asyncio.sleep)

        self.get_logger().info('Policy node initialized!')

    async def setup(self) -> None:
        # The node starts before Arena activates the controllers: wait for the
        # first joint_states before publishing the first action.
        await self.poll(lambda: self._got_joint_states, 'first joint_states')
        self.get_logger().info('First joint_states received, starting the policy loop')

        with self.sim_time_rate(POLICY_HZ) as (done, rate):
            try:
                await self._beat.acquire(POLICY_PERIOD)
                while not done.is_set():
                    dt = await rate.get()
                    self._tick(dt)
            finally:
                await self._beat.release()

    async def teardown(self) -> None:
        if self._obs_log_fh is not None:
            self._obs_log_fh.close()
            self._obs_log_fh = None
            self.get_logger().info('Observation logging stopped, file closed.')
        await self._beat.release()

    def _tick(self, dt: float) -> None:
        if dt <= 0.0 or dt > MAX_DT_S:
            # Sim clock stood still or jumped (episode reset/teleport):
            # reset the gait phase and the previous action.
            self._gait_phase = 0.0
            self.previous_action = np.zeros(12)
            dt = 0.0
        self._gait_phase = (self._gait_phase + dt * 2.0 * math.pi / GAIT_PERIOD_S) % (2.0 * math.pi)

        # Zero command when cmd_vel is missing or older than the timeout.
        cmd = self.cmd_vel_cmd
        now = self.sim_time
        if self._cmd_vel_time is None or (now - self._cmd_vel_time).to_seconds() > CMD_VEL_TIMEOUT_S:
            cmd = ZERO_CMD

        # 47-element observation, in the order the policy was trained with.
        obs = np.concatenate([
            0.25 * self.pelvis_ang_vel,                            # pelvis angular velocity
            self.gravity_in_pelvis,                                # gravity in the pelvis frame
            cmd * CMD_VEL_SCALE,                                   # [linear.x, linear.y, angular.z]
            self.leg_joint_pos - DEFAULT_ANGLES,                   # leg joint positions
            0.05 * self.leg_joint_vel,                             # leg joint velocities
            self.previous_action,                                  # previous action
            [np.sin(self._gait_phase), np.cos(self._gait_phase)],  # gait phase
        ]).astype(np.float32)

        with torch.no_grad():
            action = self.policy(torch.from_numpy(obs).unsqueeze(0))
        action_np = action[0].numpy().astype(np.float64, copy=True)
        self.previous_action = action_np

        #if self.obs_log_path and (self._last_obs_log_time is None or (now - self._last_obs_log_time).to_seconds() >= self.obs_log_interval):
        self._log_observation(now, obs, action_np)
        self._last_obs_log_time = now

        # JointGroupPositionController command: scaled action plus default angles.
        commands = 0.25 * action_np + DEFAULT_ANGLES

        msg = Float64MultiArray()
        msg.data = commands.tolist()
        self.joint_pub.publish(msg)

        # Pulse the lockstep beat with the observation time: the simulator
        # waits for each action.
        self._beat.pulse(stamp=now.to_msg())

    def _cmd_vel_callback(self, msg: Twist) -> None:
        cmd = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
        # Clamp to planar.velocity in g1/caps/mobile.yaml.
        self.cmd_vel_cmd = np.clip(cmd, CMD_VEL_LIMITS[:, 0], CMD_VEL_LIMITS[:, 1])
        self._cmd_vel_time = self.sim_time

    def _joint_states_callback(self, msg: JointState) -> None:
        if self._leg_joint_idx is None:
            by_name = {name: i for i, name in enumerate(msg.name)}
            missing = [j for j in LEG_JOINTS if j not in by_name]
            if missing:
                self.get_logger().warning(f'joint_states is missing leg joints: {missing}')
                return
            self._leg_joint_idx = [by_name[j] for j in LEG_JOINTS]
        n = len(msg.name)
        if len(msg.position) != n or len(msg.velocity) != n:
            self.get_logger().error(
                f'joint_states size mismatch: {n} names, {len(msg.position)} positions, '
                f'{len(msg.velocity)} velocities')
            return
        # The message carries all robot joints; select the 12 leg joints by name.
        self.leg_joint_pos = np.asarray(msg.position)[self._leg_joint_idx]
        self.leg_joint_vel = np.asarray(msg.velocity)[self._leg_joint_idx]
        self._got_joint_states = True

    def _imu_callback(self, msg: Imu) -> None:
        self.pelvis_ang_vel = 0.25 * np.array([
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z,
        ])
        # Go1/champ convention: invert the IMU rotation and apply it to the
        # world down-axis; gravity is a unit vector in the pelvis frame.
        R = quat_to_rotmat(msg.orientation)
        self.gravity_in_pelvis = R.T @ WORLD_DOWN

    def _log_observation(self, time, obs: np.ndarray, action: np.ndarray) -> None:
        """Log observation and action to CSV file."""
        if self._obs_log_fh is None:
            # Open file with header on first call.
            os.makedirs(os.path.dirname(self.obs_log_path), exist_ok=True)
            self._obs_log_fh = open(self.obs_log_path, 'w')
            header = 'time_s,' + ','.join(f'obs_{i}' for i in range(len(obs))) + ',' + ','.join(
                f'action_{i}' for i in range(len(action)))
            self._obs_log_fh.write(header + '\n')
            self.get_logger().info(f'Observation logging started: {self.obs_log_path}')

        time_s = time.to_seconds()
        row = f'{time_s:.6f},' + ','.join(f'{v:.6f}' for v in obs) + ',' + ','.join(f'{v:.6f}' for v in action)
        self._obs_log_fh.write(row + '\n')
        self._obs_log_fh.flush()


def main() -> None:
    PolicyNode.run_main()


if __name__ == '__main__':
    main()
