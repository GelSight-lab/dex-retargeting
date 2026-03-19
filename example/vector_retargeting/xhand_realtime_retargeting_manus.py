#!/usr/bin/env python3
"""
Real-time retargeting from Manus glove (ROS1) to physical xhand hardware.
Replaces the MediaPipe camera pipeline with Manus node poses streamed over ROS.
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../xhand'))

import time
from pathlib import Path
from typing import Optional

import numpy as np
import tyro
import rospy
from loguru import logger
from manus_msgs.msg import ManusNodePoses

from dex_retargeting.constants import (
    RobotName,
    RetargetingType,
    HandType,
    get_default_config_path,
)
from dex_retargeting.retargeting_config import RetargetingConfig
from xhand_controller import xhand_control


# ---------------------------------------------------------------------------
# Helpers (ported from arm_panda.py)
# ---------------------------------------------------------------------------

def quat_wxyz_to_rotmat(q):
    """Convert quaternion (w,x,y,z) to 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


_AXIS_PERMS = {
    "xyz": (0, 1, 2),
    "xzy": (0, 2, 1),
    "yxz": (1, 0, 2),
    "yzx": (1, 2, 0),
    "zxy": (2, 0, 1),
    "zyx": (2, 1, 0),
}


def parse_axis_sign(spec: str):
    """Parse axis sign/permutation spec into (perm_indices, sign_array).

    Spec forms:
      'sx,sy,sz'        e.g. '1,-1,-1'
      '0-7'             bit-encoded signs (bit0=Z, bit1=Y, bit2=X)
      'perm:sx,sy,sz'   e.g. 'zyx:-1,1,-1'
    """
    spec = spec.strip()
    perm = (0, 1, 2)
    if ":" in spec:
        perm_str, sign_str = spec.split(":", 1)
        perm_str = perm_str.strip().lower()
        if perm_str not in _AXIS_PERMS:
            raise ValueError(f"Permutation must be one of {list(_AXIS_PERMS)}")
        perm = _AXIS_PERMS[perm_str]
        spec = sign_str.strip()

    if spec.isdigit() and 0 <= int(spec) <= 7:
        n = int(spec)
        signs = np.array([
            1 if (n & 4) == 0 else -1,
            1 if (n & 2) == 0 else -1,
            1 if (n & 1) == 0 else -1,
        ], dtype=float)
    else:
        parts = [p.strip() for p in spec.split(",")]
        if len(parts) != 3:
            raise ValueError("Expected 'sx,sy,sz' (e.g. 1,-1,-1) or 0-7 or 'perm:sx,sy,sz'")
        signs = np.array([float(p) for p in parts], dtype=float)
    return perm, signs


def manus_to_mediapipe_keypoints(node_poses, axis_perm, axis_sign,
                                  wrist_pitch_deg=0.0, wrist_roll_deg=0.0,
                                  wrist_yaw_deg=0.0):
    """Convert Manus node_poses dict to 21-point MediaPipe-compatible keypoints.

    Returns (21, 3) array in wrist-local frame with optional axis alignment.
    Node-to-MediaPipe index mapping mirrors arm_panda.py.
    """
    MANUS_TO_MP = [
        0,
        1, 2, 3, 4,
        5, 6, 7, 9,
        10, 11, 12, 14,
        15, 16, 17, 19,
        20, 21, 22, 24,
    ]

    root = node_poses[0]
    root_pos = np.array([root.position.x, root.position.y, root.position.z])
    root_rot = quat_wxyz_to_rotmat(
        [root.orientation.w, root.orientation.x,
         root.orientation.y, root.orientation.z]
    )

    # Build optional alignment rotation (yaw/pitch/roll tuning)
    R = np.eye(3)
    if wrist_yaw_deg != 0:
        a = np.deg2rad(wrist_yaw_deg)
        Rz = np.array([[np.cos(a), -np.sin(a), 0],
                        [np.sin(a),  np.cos(a), 0],
                        [0,          0,          1]])
        R = Rz @ R
    if wrist_roll_deg != 0:
        a = np.deg2rad(wrist_roll_deg)
        Rx = np.array([[1, 0, 0],
                        [0, np.cos(a), -np.sin(a)],
                        [0, np.sin(a),  np.cos(a)]])
        R = Rx @ R
    if wrist_pitch_deg != 0:
        a = np.deg2rad(wrist_pitch_deg)
        Ry = np.array([[np.cos(a), 0, np.sin(a)],
                        [0,         1, 0],
                        [-np.sin(a), 0, np.cos(a)]])
        R = Ry @ R

    keypoints = np.zeros((21, 3), dtype=np.float32)
    for mp_idx, manus_id in enumerate(MANUS_TO_MP):
        if manus_id not in node_poses:
            rospy.logwarn_throttle(2.0, f"Manus node {manus_id} missing")
            continue
        p = node_poses[manus_id]
        world_pos = np.array([p.position.x, p.position.y, p.position.z])
        world_offset = world_pos - root_pos
        local_offset = root_rot.T @ world_offset
        offset = axis_sign * np.array([
            local_offset[axis_perm[0]],
            local_offset[axis_perm[1]],
            local_offset[axis_perm[2]]
        ])
        keypoints[mp_idx] = R @ offset

    return keypoints


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class XHandRealtimeRetargeting:
    def __init__(
        self,
        config_path: str,
        robot_dir: str,
        hand_id: int = 0,
        protocol: str = 'EtherCAT',
        serial_port: str = '/dev/ttyUSB0',
        baud_rate: int = 3000000,
        kp: float = 100,
        kd: float = 0,
        tor_max: float = 300,
        manus_topic: str = "/manus_node_poses_0",
        manus_axis_sign: str = "6",
        dex_wrist_yaw_deg: float = -180.0,
        dex_wrist_pitch_deg: float = -90.0,
        dex_target_scale: float = 1.1,
    ):
        # Setup retargeting
        RetargetingConfig.set_default_urdf_dir(str(robot_dir))
        logger.info(f"Loading retargeting config from {config_path}")
        self.retargeting = RetargetingConfig.load_from_file(config_path).build()

        optimizer_type = self.retargeting.optimizer.__class__.__name__
        logger.info(f"Using optimizer: {optimizer_type}")
        logger.info(f"Retargeting type: {self.retargeting.optimizer.retargeting_type}")

        # Setup xhand device
        logger.info(f"Initializing xhand device with {protocol}")
        self._hand_id = hand_id
        self._device = xhand_control.XHandControl()
        self._hand_command = xhand_control.HandCommand_t()

        for i in range(12):
            self._hand_command.finger_command[i].id = i
            self._hand_command.finger_command[i].kp = int(kp)
            self._hand_command.finger_command[i].ki = 0
            self._hand_command.finger_command[i].kd = int(kd)
            self._hand_command.finger_command[i].position = 0.0
            self._hand_command.finger_command[i].tor_max = int(tor_max)
            self._hand_command.finger_command[i].mode = 3  # Position mode

        self._open_device(protocol, serial_port, baud_rate)

        # Joint reordering: retargeting (alphabetical) -> xhand command order
        # Retargeting: [idx_bend, idx1, idx2, mid1, mid2, pnk1, pnk2, rng1, rng2, thb_bend, thb1, thb2]
        # XHand:       [thb_bend, thb1, thb2, idx_bend, idx1, idx2, mid1, mid2, rng1, rng2, pnk1, pnk2]
        self.retargeting_to_xhand = np.array([9, 10, 11, 0, 1, 2, 3, 4, 7, 8, 5, 6])
        logger.info(f"Joint reordering mapping: {self.retargeting_to_xhand}")

        # ROS + Manus setup
        if not rospy.core.is_initialized():
            rospy.init_node("xhand_manus_retarget", anonymous=True, disable_signals=True)
        self._axis_perm, self._axis_sign = parse_axis_sign(manus_axis_sign)
        self._dex_wrist_yaw_deg = dex_wrist_yaw_deg
        self._dex_wrist_pitch_deg = dex_wrist_pitch_deg
        self._dex_target_scale = dex_target_scale
        self._node_poses = {}
        self._sub = rospy.Subscriber(manus_topic, ManusNodePoses, self._manus_callback, queue_size=1)
        logger.info(f"Subscribed to Manus topic: {manus_topic}")
        logger.info(f"Axis perm={self._axis_perm}, sign={self._axis_sign.tolist()}")

        logger.info("Initialization complete")

    def _manus_callback(self, msg):
        self._node_poses = dict(zip(msg.node_ids, msg.poses))

    def _open_device(self, protocol: str, serial_port: str, baud_rate: int):
        """Open the xhand device."""
        if protocol == 'EtherCAT':
            ether_cat = self._device.enumerate_devices("EtherCAT")
            if ether_cat is None or not ether_cat:
                raise RuntimeError("No EtherCAT devices found")
            rsp = self._device.open_ethercat(ether_cat[0])
        elif protocol == 'RS485':
            rsp = self._device.open_serial(serial_port, baud_rate)
        else:
            raise ValueError(f"Unknown protocol: {protocol}")

        if rsp.error_code != 0:
            raise RuntimeError(f"Failed to open device: {rsp.error_message}")

        logger.info("XHand device opened successfully")

        hands = self._device.list_hands_id()
        if hands:
            self._hand_id = hands[0]
            logger.info(f"Found hand ID: {self._hand_id}")

    def send_positions(self, qpos: np.ndarray) -> bool:
        """Send joint positions (12 values, retargeting order) to xhand."""
        if len(qpos) != 12:
            logger.error(f"Expected 12 joint positions, got {len(qpos)}")
            return False

        qpos_xhand = qpos[self.retargeting_to_xhand]
        for i in range(12):
            self._hand_command.finger_command[i].position = float(qpos_xhand[i])

        error_struct = self._device.send_command(self._hand_id, self._hand_command)
        if error_struct.error_code != 0:
            logger.warning(f"send_command error: {error_struct.error_message}")
            return False
        return True

    def set_mode(self, mode: int) -> bool:
        """Set xhand control mode (0=powerless, 3=position, 5=powerful)."""
        for i in range(12):
            self._hand_command.finger_command[i].mode = mode

        error_struct = self._device.send_command(self._hand_id, self._hand_command)
        if error_struct.error_code != 0:
            logger.error(f"set_mode error: {error_struct.error_message}")
            return False

        logger.info(f"Set hand mode to {mode}")
        return True

    def run(self):
        """Run the real-time retargeting loop (Ctrl-C to quit)."""
        logger.info("Starting real-time retargeting. Press Ctrl-C to quit.")
        self.set_mode(mode=3)

        powerless_mode = False
        last_qpos = np.zeros(12)
        rate = rospy.Rate(30)

        try:
            while not rospy.is_shutdown():
                if 0 not in self._node_poses:
                    rospy.logwarn_throttle(2.0, "Waiting for Manus data...")
                    if not powerless_mode:
                        self.send_positions(last_qpos)
                    rate.sleep()
                    continue

                keypoints_21 = manus_to_mediapipe_keypoints(
                    self._node_poses,
                    self._axis_perm,
                    self._axis_sign,
                    wrist_pitch_deg=self._dex_wrist_pitch_deg,
                    wrist_yaw_deg=self._dex_wrist_yaw_deg,
                )
                keypoints_21[1:] *= self._dex_target_scale

                indices = self.retargeting.optimizer.target_link_human_indices
                origin_indices = indices[0, :]
                task_indices = indices[1, :]
                ref_value = keypoints_21[task_indices] - keypoints_21[origin_indices]

                qpos = self.retargeting.retarget(ref_value)
                qpos[0] = -qpos[0]  # thumb bend flip
                last_qpos = qpos

                qpos_xhand = qpos[self.retargeting_to_xhand]
                print(f"XHand (rad): [{', '.join(f'{x:.2f}' for x in qpos_xhand)}]")

                if not powerless_mode:
                    self.send_positions(qpos)

                rate.sleep()

        except KeyboardInterrupt:
            logger.info("Interrupted by user")

        finally:
            self.cleanup()

    def cleanup(self):
        """Clean up resources."""
        logger.info("Cleaning up...")
        self.set_mode(mode=0)
        time.sleep(0.5)
        self._device.close_device()
        logger.info("Cleanup complete")


def main(
    robot_name: RobotName = RobotName.xhand,
    retargeting_type: RetargetingType = RetargetingType.dexpilot,
    hand_type: HandType = HandType.right,
    protocol: str = "EtherCAT",
    serial_port: str = "/dev/ttyUSB0",
    baud_rate: int = 3000000,
    kp: int = 100,
    kd: int = 0,
    tor_max: int = 300,
    manus_topic: str = "/manus_node_poses_0",
    manus_axis_sign: str = "6",
    dex_wrist_yaw_deg: float = -180.0,
    dex_wrist_pitch_deg: float = -90.0,
    dex_target_scale: float = 1.1,
):
    """
    Real-time retargeting from Manus glove to physical xhand hardware.

    Args:
        robot_name: Robot identifier (should be 'xhand')
        retargeting_type: Type of retargeting algorithm
        hand_type: Which hand to track ('left' or 'right')
        protocol: XHand communication protocol ('EtherCAT' or 'RS485')
        serial_port: Serial port for RS485
        baud_rate: Baud rate for RS485
        kp: Position control gain
        kd: Derivative control gain
        tor_max: Maximum torque
        manus_topic: ROS topic for Manus node poses
        manus_axis_sign: Axis sign/permutation spec (e.g. '6', '1,-1,-1', 'zyx:-1,1,1')
        dex_wrist_yaw_deg: Yaw rotation applied to keypoints before retargeting
        dex_wrist_pitch_deg: Pitch rotation applied to keypoints before retargeting
        dex_target_scale: Scale finger keypoints away from wrist (>1 = more spread)
    """
    config_path = get_default_config_path(robot_name, retargeting_type, hand_type)
    robot_dir = Path(__file__).absolute().parent.parent.parent / "assets" / "robots" / "hands"

    logger.info("Starting XHand real-time retargeting (Manus glove)")
    logger.info(f"  Robot: {robot_name}, Retargeting: {retargeting_type}, Hand: {hand_type}")
    logger.info(f"  Protocol: {protocol}, kp={kp}, kd={kd}, tor_max={tor_max}")
    logger.info(f"  Manus topic: {manus_topic}, axis_sign: {manus_axis_sign}")

    retargeting_system = XHandRealtimeRetargeting(
        config_path=str(config_path),
        robot_dir=str(robot_dir),
        protocol=protocol,
        serial_port=serial_port,
        baud_rate=baud_rate,
        kp=kp,
        kd=kd,
        tor_max=tor_max,
        manus_topic=manus_topic,
        manus_axis_sign=manus_axis_sign,
        dex_wrist_yaw_deg=dex_wrist_yaw_deg,
        dex_wrist_pitch_deg=dex_wrist_pitch_deg,
        dex_target_scale=dex_target_scale,
    )

    retargeting_system.run()
    logger.info("Done!")


if __name__ == "__main__":
    tyro.cli(main)
