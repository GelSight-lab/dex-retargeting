"""
FrankaPyArm — adapted from tac_foundation/third_party/tidybot2/frankapy_arm.py.

Changes from the original:
  - Removed dependency on tac_foundation's ik_solver and constants modules.
  - Default arm configs are defined inline (see FRANKA_ARM_CONFIG below).
  - IK solver is not instantiated (set to None); return_home_impedance falls
    back to joint-space reset instead.
  - YARG gripper support removed; only the standard Franka gripper is supported.
  - POLICY_CONTROL_PERIOD replaced by a configurable control_rate parameter
    (default 30 Hz).
"""

from typing import Dict, Any, Optional
import time
import threading
import numpy as np
import os

from frankapy import FrankaArm
from frankapy import FrankaConstants as FC
from frankapy import SensorDataMessageType
from frankapy.proto_utils import sensor_proto2ros_msg, make_sensor_group_msg
from frankapy.proto import PosePositionSensorMessage, JointPositionSensorMessage
from franka_interface_msgs.msg import SensorDataGroup
from autolab_core import RigidTransform
import rospy


# ---------------------------------------------------------------------------
# Default arm configs
# robot_num 1 = left arm (gelsight-panda), 2 = right arm (gelsight-panda-1)
# ---------------------------------------------------------------------------
_HOME_QPOS = [0.0, -0.785398163, 0.0, -2.35619449, 0.0, 1.57079633, 0.785398163]

FRANKA_ARM_CONFIG = {
    "left": {
        "robot_num": 1,
        "init_qpos": _HOME_QPOS,
        "gripper_control_speed": 0.1,
        "gripper_control_force": 20,
    },
    "right": {
        "robot_num": 2,
        "init_qpos": _HOME_QPOS,
        "gripper_control_speed": 0.1,
        "gripper_control_force": 20,
    },
}


class FrankaPyArm:
    """
    Franka arm interface using frankapy library.
    Designed for the iamlab-cmu / Adelson-lab panda setup:
    franka-interface running on a realtime PC, frankapy on the main PC.

    Typical teleop usage:
        arm = FrankaPyArm(side="right")
        arm.reset()
        arm.start_impedance_control(use_smooth_teleop=True)
        arm.send_pose_goal(new_pose)   # called every frame
        arm.stop_impedance_control()
        arm.close()
    """

    def __init__(
        self,
        config: Dict[str, Any] = None,
        side: str = "left",
        use_gripper: bool = False,
        debug: bool = False,
        control_rate: float = 30.0,
        track_external_ft: Optional[bool] = None,
        track_disturbance_force: Optional[bool] = None,
    ):
        """
        Args:
            config: arm config dict. Defaults to FRANKA_ARM_CONFIG[side].
            side: 'left' or 'right' — used when config is None.
            use_gripper: connect the Franka gripper.
            debug: enable verbose logging to file.
            control_rate: Hz for the impedance control publisher (default 30).
            track_external_ft / track_disturbance_force: enable FT monitoring.
        """
        if config is None:
            config = FRANKA_ARM_CONFIG[side]

        self.config = self._resolve_config_paths(config)
        self.use_gripper = use_gripper
        self.debug = debug
        self.control_rate = control_rate

        if track_external_ft is None:
            track_external_ft = track_disturbance_force if track_disturbance_force is not None else False
        self.track_external_ft = bool(track_external_ft)
        self.track_disturbance_force = self.track_external_ft  # backward compat alias

        self.gripper_control_speed = self.config.get("gripper_control_speed", 0.1)
        self.gripper_control_force = self.config.get("gripper_control_force", 20)

        self.cartesian_impedance = [600, 600, 600, 30, 30, 30]

        # External FT tracking (thread-safe)
        self.external_ft = np.zeros(6)
        self.ft_bias = np.zeros(6)
        self.external_ft_lock = threading.Lock()
        self.force_monitor_thread = None
        self.force_monitor_active = False

        # Connect to robot
        robot_num = self.config.get('robot_num', 1)
        rosnode_name = f'franka_arm_client_{robot_num}'
        should_init_node = not rospy.core.is_initialized()

        print(f"Connecting robot {robot_num}...")
        try:
            self.robot = FrankaArm(
                rosnode_name=rosnode_name,
                with_gripper=use_gripper,
                robot_num=robot_num,
                init_node=should_init_node,
            )
        except Exception as e:
            raise RuntimeError(f"FRANKA_ARM_INIT_FAILED: {e}") from e

        print("frankapy interface connected!")

        # IK solver not loaded — not needed for Cartesian impedance teleop.
        self.ik_solver = None
        self.gripper_state = np.array([0.0])

        # Command timing
        self.last_command_time = 0
        self.command_interval = 0.05

        # Cartesian trajectory publishing
        self.traj_publisher = None
        self.traj_id = 0
        self.init_time = None
        self.traj_rate = None
        self.use_smooth_teleop = False
        self.last_published_time = 0
        self.last_commanded_pos = None
        self.last_commanded_quat = None

        # Joint trajectory publishing
        self.joint_traj_publisher = None
        self.joint_traj_id = 0
        self.joint_init_time = None
        self.last_commanded_joints = None

        # Impedance control state
        self.impedance_control_active = False
        self.current_cartesian_impedances = self.cartesian_impedance.copy()
        self.joint_impedance_control_active = False

        # Speed limits
        self.max_translation_speed = 0.07   # m/s
        self.max_rotation_speed = 0.2       # rad/s
        self.impedance_control_rate = control_rate
        self.joint_control_rate = control_rate

        # Debug logging
        if self.debug:
            import datetime
            log_filename = f"frankapy_teleop_debug_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            self.debug_log_file = open(log_filename, 'w')
            print(f"Debug logging to: {log_filename}")
        else:
            self.debug_log_file = None

    # =========================================================================
    # Basic control
    # =========================================================================

    def stop_skill(self, silent=False):
        try:
            self.robot.stop_skill()
            if not silent:
                print('Stopped skill')
        except Exception as e:
            if not silent and self.debug:
                print(f'Note: Could not stop skill: {e}')

    def reset(self):
        """Reset robot to home joint configuration."""
        print("Resetting FrankaPy arm...")
        self.stop_skill(silent=True)
        time.sleep(0.5)
        init_qpos = self.config.get("init_qpos", [0, -0.785, 0, -2.356, 0, 1.571, 0.785])
        self.robot.goto_joints(init_qpos, duration=2.0, use_impedance=True, block=True)
        time.sleep(2.0)
        if self.use_gripper:
            self.robot.open_gripper()
            self.gripper_state = np.array([0.08])
        else:
            self.gripper_state = np.array([0.0])
        print("FrankaPy arm reset complete!")

    def execute_action(self, action):
        """Execute action dict {arm_pos, arm_quat, gripper_pos} on the robot."""
        current_time = time.time()
        if 'arm_pos' in action:
            target_pos = action['arm_pos']
            target_quat = self.last_commanded_quat
        else:
            target_pos = self.last_commanded_pos
            target_quat = self.last_commanded_quat
        try:
            pose = RigidTransform(
                rotation=self._quat_to_rotation_matrix(target_quat),
                translation=target_pos,
                from_frame='franka_tool',
                to_frame='world',
            )
            if self.use_smooth_teleop and self.traj_publisher is not None:
                self._publish_trajectory_pose(pose)
            else:
                self.robot.goto_pose(pose, duration=0.1, use_impedance=False, block=False)
            self.last_command_time = current_time
        except Exception as e:
            if "skill is active" not in str(e).lower():
                print(f"Motion command failed: {e}")

        if 'gripper_pos' in action and self.use_gripper:
            gripper_width = float(action['gripper_pos']) * 0.08
            try:
                self.robot.goto_gripper(gripper_width, speed=self.gripper_control_speed,
                                        force=self.gripper_control_force, block=False)
                self.gripper_state = np.array([gripper_width])
            except Exception as e:
                if "skill is active" not in str(e).lower():
                    print(f"Gripper command failed: {e}")

    def _publish_trajectory_pose(self, pose):
        """Publish a pose waypoint to the active dynamic trajectory."""
        timestamp = rospy.Time.now().to_time() - self.init_time
        quat = self._rotation_matrix_to_quat(pose.rotation)
        traj_gen_proto_msg = PosePositionSensorMessage(
            id=self.traj_id,
            timestamp=timestamp,
            position=pose.translation,
            quaternion=np.roll(quat, 1),  # frankapy expects [w,x,y,z]
        )
        ros_msg = make_sensor_group_msg(
            trajectory_generator_sensor_msg=sensor_proto2ros_msg(
                traj_gen_proto_msg, SensorDataMessageType.POSE_POSITION
            ),
        )
        self.traj_publisher.publish(ros_msg)
        self.last_published_time = rospy.Time.now().to_time()
        self.last_commanded_pos = pose.translation.copy()
        self.last_commanded_quat = quat.copy()
        if self.debug:
            log_msg = f'[PUBLISH] Waypoint {self.traj_id}: pos={pose.translation}, quat={quat}, t={timestamp:.3f}\n'
            print(log_msg.strip())
            self.debug_log_file.write(log_msg)
            self.debug_log_file.flush()
        self.traj_id += 1

    def get_state(self):
        """Get current robot state dict."""
        joint_positions = self.robot.get_joints()
        if self.use_smooth_teleop and self.last_commanded_pos is not None:
            eef_position = self.last_commanded_pos
            eef_quat = self.last_commanded_quat
            if self.debug:
                actual_pose = self.robot.get_pose()
                actual_quat = self._rotation_matrix_to_quat(actual_pose.rotation)
                lag_mm = np.linalg.norm(eef_position - actual_pose.translation) * 1000
                log_msg = (f"[GET_STATE] Commanded pos: {eef_position}, quat: {eef_quat}\n"
                           f"[GET_STATE] Actual    pos: {actual_pose.translation}, quat: {actual_quat}\n"
                           f"[GET_STATE] Lag: {lag_mm:.1f}mm\n")
                print(log_msg.strip())
                self.debug_log_file.write(log_msg)
                self.debug_log_file.flush()
        else:
            pose = self.robot.get_pose()
            eef_position = pose.translation
            eef_quat = self._rotation_matrix_to_quat(pose.rotation)

        if self.use_gripper:
            try:
                gripper_width = self.robot.get_gripper_width()
                gripper_state = gripper_width / 0.08
            except Exception:
                gripper_state = (self.gripper_state[0] / 0.08
                                 if isinstance(self.gripper_state, np.ndarray)
                                 else self.gripper_state / 0.08)
        else:
            gripper_state = 0.0

        return {
            'arm_position': joint_positions,
            'arm_pos': eef_position,
            'arm_quat': eef_quat,
            'gripper_pos': gripper_state,
        }

    def close(self):
        """Stop skills and close connection."""
        self.stop_skill(silent=True)
        print("Closing FrankaPy arm...")
        if self.use_gripper:
            self.robot.open_gripper()
        if self.debug_log_file is not None:
            self.debug_log_file.close()
            print("Debug log file closed")

    # =========================================================================
    # Impedance / Cartesian streaming
    # =========================================================================

    def start_impedance_control(self, cartesian_impedances=None, duration=10000.0,
                                use_smooth_teleop=False):
        """
        Start a long-running dynamic Cartesian impedance skill.

        Args:
            cartesian_impedances: [tx, ty, tz, rx, ry, rz] in N/m and Nm/rad.
            duration: skill duration in seconds.
            use_smooth_teleop: track last commanded pose instead of actual pose
                               in get_state() to reduce apparent lag.
        """
        if self.impedance_control_active:
            print("Impedance control already active. Call stop_impedance_control() first.")
            return False
        if cartesian_impedances is None:
            cartesian_impedances = self.cartesian_impedance
        print(f"Starting impedance control with impedances: {cartesian_impedances}")
        self.use_smooth_teleop = use_smooth_teleop
        success = self._start_dynamic_control(cartesian_impedances=cartesian_impedances,
                                              duration=duration)
        if success:
            mode = "with smooth teleop" if use_smooth_teleop else "for policy rollout"
            print(f"Impedance control ready {mode}.")
        else:
            print("Failed to start impedance control.")
        return success

    def stop_impedance_control(self, silent=False):
        if not self.impedance_control_active:
            return
        print("Stopping impedance control...")
        self.stop_skill()
        time.sleep(0.2)
        self.impedance_control_active = False
        self.use_smooth_teleop = False
        if not silent:
            print("Impedance control stopped.")

    def stop_gripper(self):
        """Open gripper (call before program exit)."""
        if self.use_gripper:
            try:
                self.robot.open_gripper()
            except Exception as e:
                print(f"Error stopping gripper: {e}")

    def update_impedance(self, cartesian_impedances):
        """Stop and restart impedance control with new impedances."""
        if not self.impedance_control_active:
            print("Impedance control not active.")
            return False
        self.stop_impedance_control()
        return self.start_impedance_control(cartesian_impedances=cartesian_impedances)

    def set_speed_limits(self, max_translation_speed=0.1, max_rotation_speed=0.4,
                         control_rate=None):
        if max_translation_speed is not None:
            self.max_translation_speed = max_translation_speed
        if max_rotation_speed is not None:
            self.max_rotation_speed = max_rotation_speed
        if control_rate is not None:
            self.impedance_control_rate = control_rate
            self.joint_control_rate = control_rate

    def send_pose_goal(self, pose, use_speed_limit=True):
        """
        Send a Cartesian pose goal to the active impedance controller.

        Args:
            pose: RigidTransform or dict with 'translation' and 'rotation'/'quaternion'.
            use_speed_limit: interpolate waypoints to respect max speed limits.
        """
        if not self.impedance_control_active:
            print("Impedance control not active. Call start_impedance_control() first.")
            return False
        if isinstance(pose, dict):
            rotation = (self._quat_to_rotation_matrix(pose['quaternion'])
                        if 'quaternion' in pose else pose['rotation'])
            pose = RigidTransform(rotation=rotation, translation=pose['translation'],
                                  from_frame='franka_tool', to_frame='world')
        if use_speed_limit:
            self._send_pose_with_speed_limit(pose)
        else:
            self._publish_trajectory_pose(pose)
        return True

    # =========================================================================
    # Joint impedance streaming
    # =========================================================================

    def start_joint_impedance_control(self, duration=10000.0, ignore_virtual_walls=True):
        """Start dynamic joint impedance control for joint-space streaming."""
        if self.joint_impedance_control_active:
            print("Joint impedance control already active.")
            return False
        try:
            self.joint_traj_publisher = rospy.Publisher(
                FC.DEFAULT_SENSOR_PUBLISHER_TOPIC, SensorDataGroup, queue_size=1000
            )
            current_joints = self.robot.get_joints()
            self.robot.goto_joints(
                current_joints,
                duration=duration,
                dynamic=True,
                buffer_time=10,
                ignore_virtual_walls=ignore_virtual_walls,
            )
            self.joint_traj_id = 0
            self.joint_init_time = rospy.Time.now().to_time()
            self.last_commanded_joints = np.array(current_joints)
            self.joint_impedance_control_active = True
            return True
        except Exception as e:
            print(f"Failed to start joint impedance control: {e}")
            self.joint_impedance_control_active = False
            return False

    def stop_joint_impedance_control(self, silent: bool = True):
        if not self.joint_impedance_control_active:
            return False
        try:
            self.stop_skill(silent=silent)
        except Exception:
            pass
        self.joint_impedance_control_active = False
        return True

    def send_joint_goal(self, joints):
        """Publish a joint goal to the dynamic joint controller."""
        if not self.joint_impedance_control_active:
            print("Joint impedance control not active. Call start_joint_impedance_control() first.")
            return False
        self.joint_traj_id += 1
        timestamp = rospy.Time.now().to_time() - self.joint_init_time
        traj_gen_proto_msg = JointPositionSensorMessage(
            id=self.joint_traj_id, timestamp=timestamp, joints=joints
        )
        ros_msg = make_sensor_group_msg(
            trajectory_generator_sensor_msg=sensor_proto2ros_msg(
                traj_gen_proto_msg, SensorDataMessageType.JOINT_POSITION
            )
        )
        self.joint_traj_publisher.publish(ros_msg)
        self.last_commanded_joints = np.array(joints)
        return True

    # =========================================================================
    # Force / torque monitoring
    # =========================================================================

    def start_force_monitoring(self, update_rate=100.0):
        if self.force_monitor_active:
            print("Force monitoring already active")
            return
        try:
            self.robot.goto_pose(self.robot.get_pose(), use_impedance=True,
                                 cartesian_impedances=self.cartesian_impedance,
                                 duration=10000, block=False)
        except Exception:
            pass
        self.force_monitor_active = True
        self.force_monitor_thread = threading.Thread(
            target=self._force_monitor_loop, args=(update_rate,), daemon=True
        )
        self.force_monitor_thread.start()
        print(f"Force monitoring started at {update_rate}Hz")

    def stop_force_monitoring(self):
        if not self.force_monitor_active:
            return
        self.force_monitor_active = False
        if self.force_monitor_thread is not None:
            self.force_monitor_thread.join(timeout=1.0)
            self.force_monitor_thread = None
        self.stop_skill()
        print("Force monitoring stopped")

    def get_external_ft(self):
        """Return current external force/torque [fx,fy,fz,tx,ty,tz] (thread-safe)."""
        with self.external_ft_lock:
            return self.external_ft.copy()

    def tare_force_torque(self):
        """Zero the FT readings based on the current average over 50 samples."""
        try:
            samples = []
            for _ in range(50):
                F_ext_K = self.robot.get_ee_force_torque()
                samples.append(np.concatenate([-F_ext_K[:3], -F_ext_K[3:]]))
                time.sleep(0.01)
            with self.external_ft_lock:
                self.ft_bias = np.mean(samples, axis=0)
                self.external_ft = np.zeros(6)
            print(f"FT tared. Bias: {self.ft_bias}")
        except Exception as e:
            print(f"Failed to tare FT: {e}")

    def get_disturbance_force(self):
        """Deprecated alias for get_external_ft()."""
        return self.get_external_ft()

    def _force_monitor_loop(self, update_rate):
        sleep_time = 1.0 / update_rate
        while self.force_monitor_active:
            try:
                F_ext_K = self.robot.get_ee_force_torque()
                raw_ft = np.concatenate([-F_ext_K[:3], -F_ext_K[3:]])
                with self.external_ft_lock:
                    self.external_ft = raw_ft - self.ft_bias
            except Exception as e:
                if self.debug:
                    print(f"Force monitor error: {e}")
            time.sleep(sleep_time)

    # =========================================================================
    # Additional API
    # =========================================================================

    def reset_joints(self, duration=5, block=True):
        self.robot.reset_joints(duration=duration, block=block)

    def return_home_impedance(self):
        """Return to home position via joint reset (IK solver not loaded)."""
        if not self.impedance_control_active:
            print("Impedance control not active.")
            return False
        print("Returning home via joint reset...")
        self.stop_impedance_control()
        self.reset_joints(duration=5, block=True)
        return True

    def get_pose(self):
        return self.robot.get_pose()

    def get_ee_pose_base_frame(self):
        pose = self.robot.get_pose()
        quat_xyzw = self._rotation_matrix_to_quat(pose.rotation)
        return np.concatenate([pose.translation, quat_xyzw])

    def goto_pose(self, target_transform, duration=3.0, use_impedance=False,
                  block=True, ignore_errors=True):
        try:
            self.robot.goto_pose(target_transform, duration=duration,
                                 use_impedance=use_impedance, block=block)
        except Exception as e:
            if not ignore_errors:
                raise
            print(f"Motion error (ignored): {e}")

    def get_joints(self):
        return np.array(self.robot.get_joints())

    def get_joint_torques(self):
        """Return current joint torques (7-element array, N·m)."""
        return np.array(self.robot.get_joint_torques())

    def open_gripper(self):
        if self.use_gripper:
            self.robot.open_gripper()

    def close_gripper(self):
        if self.use_gripper:
            self.robot.close_gripper()

    def goto_gripper(self, width_norm, speed=None, force=None, block=True):
        """width_norm in [0,1] where 1 = fully open (~0.08 m)."""
        if not self.use_gripper:
            return False
        width_m = float(np.clip(width_norm, 0.0, 1.0)) * 0.08
        try:
            self.robot.goto_gripper(
                width_m,
                speed=speed or self.gripper_control_speed,
                force=force or self.gripper_control_force,
                block=block,
            )
            self.gripper_state = np.array([width_m])
            return True
        except Exception as e:
            if "skill is active" not in str(e).lower():
                print(f"Gripper command failed: {e}")
            return False

    def get_gripper_width(self):
        if self.use_gripper:
            return self.robot.get_gripper_width()
        return 0.0

    def run_guide_mode(self, duration=100.0):
        self.stop_skill(silent=True)
        print(f"Applying 0 force-torque control for {duration}s")
        self.robot.run_guide_mode(duration)

    def run_selective_guide_mode(self, duration=100.0, use_impedance=True,
                                  use_ee_frame=True, cartesian_impedances=None):
        self.stop_skill(silent=True)
        if cartesian_impedances is None:
            cartesian_impedances = [0.0, 0.0, 0.0, 50.0, 50.0, 50.0]
        self.robot.selective_guidance_mode(duration, use_impedance=use_impedance,
                                           use_ee_frame=use_ee_frame,
                                           cartesian_impedances=cartesian_impedances)

    # =========================================================================
    # Internal helpers
    # =========================================================================

    def _start_dynamic_control(self, cartesian_impedances=None, duration=100000.0):
        if cartesian_impedances is None:
            cartesian_impedances = self.cartesian_impedance
        self.stop_skill(silent=True)
        time.sleep(0.2)

        if self.traj_publisher is None:
            robot_num = self.config.get('robot_num', 1)
            topic_name = (FC.ALTERNATIVE_SENSOR_PUBLISHER_TOPIC
                          if robot_num != 1 else FC.DEFAULT_SENSOR_PUBLISHER_TOPIC)
            self.traj_publisher = rospy.Publisher(topic_name, SensorDataGroup, queue_size=10)
            self.traj_rate = rospy.Rate(self.control_rate)

        time.sleep(0.1)
        current_pose = self.robot.get_pose()
        try:
            self.robot.goto_pose(
                current_pose,
                duration=duration,
                dynamic=True,
                buffer_time=10.0,
                block=False,
                use_impedance=False,
                cartesian_impedances=cartesian_impedances,
            )
            time.sleep(0.3)
            self.traj_id = 0
            self.init_time = rospy.Time.now().to_time()
            self.last_published_time = self.init_time
            actual_pose = self.robot.get_pose()
            self.last_commanded_pos = actual_pose.translation.copy()
            self.last_commanded_quat = self._rotation_matrix_to_quat(actual_pose.rotation)
            self.impedance_control_active = True
            self.current_cartesian_impedances = cartesian_impedances
            return True
        except Exception as e:
            print(f"Failed to start dynamic control: {e}")
            self.use_smooth_teleop = False
            self.impedance_control_active = False
            return False

    def _send_pose_with_speed_limit(self, target_pose):
        """Interpolate waypoints so the robot never exceeds max speed."""
        import quaternion as nq
        current_pose = self.robot.get_pose()
        trans_dist = np.linalg.norm(target_pose.translation - current_pose.translation)
        q_cur = nq.from_rotation_matrix(current_pose.rotation)
        q_tgt = nq.from_rotation_matrix(target_pose.rotation)
        dot = abs(q_cur.w * q_tgt.w + q_cur.x * q_tgt.x +
                  q_cur.y * q_tgt.y + q_cur.z * q_tgt.z)
        rot_dist = 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))
        period = 1.0 / self.impedance_control_rate
        required_time = max(
            trans_dist / self.max_translation_speed if trans_dist > 0 else 0,
            rot_dist / self.max_rotation_speed if rot_dist > 0 else 0,
        )
        n = int(np.ceil(required_time / period))
        if n <= 1:
            self._publish_trajectory_pose(target_pose)
            return
        for i in range(1, n + 1):
            t = i / n
            interp_trans = current_pose.translation * (1 - t) + target_pose.translation * t
            interp_quat = nq.slerp(q_cur, q_tgt, 0, 1, t)
            interp_rot = nq.as_rotation_matrix(interp_quat)
            self._publish_trajectory_pose(
                RigidTransform(rotation=interp_rot, translation=interp_trans,
                               from_frame='franka_tool', to_frame='world')
            )
            if i < n:
                time.sleep(period)

    @staticmethod
    def _quat_to_rotation_matrix(quat):
        """(x, y, z, w) -> 3x3 rotation matrix."""
        q = np.array(quat[:4], dtype=np.float64, copy=True)
        nq = np.dot(q, q)
        if nq < np.finfo(float).eps * 4.0:
            return np.identity(3)
        q *= np.sqrt(2.0 / nq)
        o = np.outer(q, q)
        return np.array([
            [1.0 - o[1, 1] - o[2, 2], o[0, 1] - o[2, 3], o[0, 2] + o[1, 3]],
            [o[0, 1] + o[2, 3], 1.0 - o[0, 0] - o[2, 2], o[1, 2] - o[0, 3]],
            [o[0, 2] - o[1, 3], o[1, 2] + o[0, 3], 1.0 - o[0, 0] - o[1, 1]],
        ], dtype=np.float64)

    @staticmethod
    def _rotation_matrix_to_quat(R):
        """3x3 rotation matrix -> (x, y, z, w) quaternion."""
        R = np.asarray(R, dtype=np.float64)
        q = np.empty(4, dtype=np.float64)
        t = R[0, 0] + R[1, 1] + R[2, 2] + 1.0
        if t > 1.0:
            s = 0.5 / np.sqrt(t)
            q[3] = 0.25 / s
            q[0] = (R[2, 1] - R[1, 2]) * s
            q[1] = (R[0, 2] - R[2, 0]) * s
            q[2] = (R[1, 0] - R[0, 1]) * s
        else:
            i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
            if i == 0:
                t = 1.0 + R[0, 0] - R[1, 1] - R[2, 2]
                s = 0.5 / np.sqrt(t)
                q[0] = 0.25 / s
                q[1] = (R[0, 1] + R[1, 0]) * s
                q[2] = (R[0, 2] + R[2, 0]) * s
                q[3] = (R[2, 1] - R[1, 2]) * s
            elif i == 1:
                t = 1.0 - R[0, 0] + R[1, 1] - R[2, 2]
                s = 0.5 / np.sqrt(t)
                q[0] = (R[0, 1] + R[1, 0]) * s
                q[1] = 0.25 / s
                q[2] = (R[1, 2] + R[2, 1]) * s
                q[3] = (R[0, 2] - R[2, 0]) * s
            else:
                t = 1.0 - R[0, 0] - R[1, 1] + R[2, 2]
                s = 0.5 / np.sqrt(t)
                q[0] = (R[0, 2] + R[2, 0]) * s
                q[1] = (R[1, 2] + R[2, 1]) * s
                q[2] = 0.25 / s
                q[3] = (R[1, 0] - R[0, 1]) * s
        q /= np.linalg.norm(q)
        return q  # xyzw

    @staticmethod
    def _resolve_config_paths(config: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve relative URDF paths to absolute paths based on this file's location."""
        config = config.copy()
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if "urdf_path" in config and not os.path.isabs(config["urdf_path"]):
            config["urdf_path"] = os.path.join(base_dir, config["urdf_path"])
        if "urdf_package_dirs" in config:
            config["urdf_package_dirs"] = [
                d if os.path.isabs(d) else os.path.join(base_dir, d)
                for d in config["urdf_package_dirs"]
            ]
        return config
