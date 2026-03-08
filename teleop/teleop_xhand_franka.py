#!/usr/bin/env python3
"""
Teleop: xhand finger retargeting + Franka wrist control.

Components are kept separate and composed here:
  - dex_retargeting + SingleHandDetector  -->  xhand finger commands
  - WristTracker                          -->  Franka arm Cartesian commands

Wrist control uses delta/incremental Cartesian control so no hand-eye
calibration is needed to get started. Provide --cam-to-robot-R (a 3x3
rotation matrix as a flat 9-float list) when you have a calibration to
map camera-frame deltas into robot-base-frame deltas correctly.

Wrist 3-D position is obtained from the RealSense depth stream when
available; otherwise it falls back to normalised 2-D image coordinates
(no depth axis, but x/y teleop still works).
"""

import sys
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tyro
from loguru import logger

# ---- dex-retargeting -------------------------------------------------------
from dex_retargeting.constants import (
    RobotName,
    RetargetingType,
    HandType,
    get_default_config_path,
)
from dex_retargeting.retargeting_config import RetargetingConfig

# ---- local helpers ---------------------------------------------------------
# teleop/ sits at repo root; example/ is the sibling dir with all components
_EXAMPLE_DIR = Path(__file__).parent.parent / "example"
sys.path.append(str(_EXAMPLE_DIR / "vector_retargeting"))
sys.path.append(str(_EXAMPLE_DIR / "xhand"))

from single_hand_detector import SingleHandDetector
from xhand_controller import xhand_control

# ---- franka module ---------------------------------------------------------
sys.path.append(str(_EXAMPLE_DIR))
from franka import FrankaPyArm, FRANKA_ARM_CONFIG
from autolab_core import RigidTransform


# ---------------------------------------------------------------------------
# Wrist tracker: turns MediaPipe output into Franka pose goals
# ---------------------------------------------------------------------------

class WristTracker:
    """
    Converts per-frame wrist observations into incremental Franka pose commands.

    Coordinate convention (matches show_franka_retargeting.py):
      wrist_3d input: [x_pixels, y_pixels, z_meters]
      camera->robot mapping (camera rotated 90° CCW around Z):
        robot_x = z_meters          (depth → forward)
        robot_y = -x_meters         (horizontal → lateral, flipped)
        robot_z = -y_meters         (vertical → up/down, flipped)
      where x/y_meters are obtained via pinhole deprojection.

    Arm rotation is held fixed at the pose set when reset_reference() is called.
    """

    # Pinhole approximation for 640×480 RealSense
    _FX = 600.0
    _CX = 320.0
    _CY = 240.0

    def __init__(
        self,
        franka: FrankaPyArm,
        pos_scale: float = 1.0,
        alpha: float = 0.3,
        max_step: float = 0.03,
    ):
        self.franka = franka
        self.pos_scale = pos_scale
        self.alpha = alpha          # EMA smoothing on deltas
        self.max_step = max_step    # max translation per step (m)

        self.motion_enabled: bool = False

        self._last_wrist: Optional[np.ndarray] = None   # robot-frame wrist pos
        self._last_delta: np.ndarray = np.zeros(3, dtype=np.float32)
        self._last_target: Optional[np.ndarray] = None  # accumulated robot target pos
        self._fixed_rot: Optional[np.ndarray] = None    # rotation held fixed

    def reset_reference(self):
        """Capture current arm pose as new reference (call after homing)."""
        state = self.franka.get_state()
        self._last_target = np.array(state["arm_pos"], dtype=np.float32)
        self._fixed_rot = FrankaPyArm._quat_to_rotation_matrix(state["arm_quat"])
        self._last_wrist = None
        self._last_delta = np.zeros(3, dtype=np.float32)

    def reset(self):
        """Forget last wrist position (call when hand disappears)."""
        self._last_wrist = None
        self._last_delta = np.zeros(3, dtype=np.float32)

    def _to_robot_frame(self, wrist_3d: np.ndarray) -> np.ndarray:
        """Convert [x_px, y_px, z_m] to robot-frame position vector."""
        z = float(wrist_3d[2]) if float(wrist_3d[2]) > 0.1 else 0.5
        x_m = (float(wrist_3d[0]) - self._CX) * z / self._FX
        y_m = (float(wrist_3d[1]) - self._CY) * z / self._FX
        return np.array([z, -x_m, -y_m], dtype=np.float32)

    def update(self, wrist_3d: np.ndarray):
        """
        Call once per frame when a hand is detected.

        Args:
            wrist_3d: [x_pixels, y_pixels, z_meters] wrist observation.
        """
        if self._last_target is None:
            self.reset_reference()

        wrist_robot = self._to_robot_frame(wrist_3d)

        if self._last_wrist is None:
            self._last_wrist = wrist_robot
            return

        if not self.motion_enabled:
            # Keep reference updated so there's no jump when motion is enabled
            self._last_wrist = wrist_robot
            return

        # -- position delta --------------------------------------------------
        delta = (wrist_robot - self._last_wrist) * self.pos_scale
        self._last_wrist = wrist_robot

        # clamp magnitude
        norm = float(np.linalg.norm(delta))
        if norm > self.max_step:
            delta = delta * (self.max_step / norm)

        # EMA smoothing
        delta = self.alpha * delta + (1.0 - self.alpha) * self._last_delta
        self._last_delta = delta

        target = self._last_target + delta

        # -- send to Franka --------------------------------------------------
        self.franka.send_pose_goal(
            {"translation": target, "rotation": self._fixed_rot},
            use_speed_limit=False,
        )
        self._last_target = target


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------

def _open_realsense(serial: Optional[str] = None):
    """
    Open a RealSense camera with colour + depth streams aligned to colour.
    Returns (pipeline, align, intrinsics) or raises RuntimeError.
    """
    import pyrealsense2 as rs

    ctx = rs.context()
    devices = ctx.query_devices()
    if not devices:
        raise RuntimeError("No RealSense devices found")

    pipeline = rs.pipeline()
    cfg = rs.config()
    if serial:
        cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(cfg)

    align = rs.align(rs.stream.color)
    depth_sensor = profile.get_device().first_depth_sensor()
    _ = depth_sensor.get_depth_scale()

    color_stream = profile.get_stream(rs.stream.color)
    intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
    return pipeline, align, intrinsics


def _get_wrist_3d_realsense(keypoint_2d, depth_frame, w: int, h: int) -> Optional[np.ndarray]:
    """Return [x_px, y_px, z_m] for the wrist landmark using RealSense depth.

    Uses a small window median for robustness. Returns None if depth is invalid.
    """
    lm = keypoint_2d.landmark[0]
    u = int(np.clip(lm.x * w, 0, w - 1))
    v = int(np.clip(lm.y * h, 0, h - 1))

    # Median depth over a 5×5 window
    win = 2
    depths = []
    for dy in range(-win, win + 1):
        for dx in range(-win, win + 1):
            d = depth_frame.get_distance(
                int(np.clip(u + dx, 0, w - 1)),
                int(np.clip(v + dy, 0, h - 1)),
            )
            if 0.1 < d < 2.0:
                depths.append(d)
    if not depths:
        return None
    return np.array([u, v, float(np.median(depths))], dtype=np.float32)


def _get_wrist_2d_fallback(keypoint_2d, w: int = 640, h: int = 480) -> np.ndarray:
    """Return [x_px, y_px, 0.5] when depth is unavailable."""
    lm = keypoint_2d.landmark[0]
    return np.array([lm.x * w, lm.y * h, 0.5], dtype=np.float32)


# ---------------------------------------------------------------------------
# Main teleop loop
# ---------------------------------------------------------------------------

class XHandFrankaTeleop:
    """
    Composes xhand finger retargeting and Franka wrist teleoperation.
    """

    def __init__(
        self,
        # --- retargeting / xhand ---
        config_path: str,
        robot_dir: str,
        hand_id: int = 0,
        protocol: str = "EtherCAT",
        serial_port: str = "/dev/ttyUSB0",
        baud_rate: int = 3000000,
        kp: float = 100,
        kd: float = 0,
        tor_max: float = 300,
        # --- franka ---
        franka_side: str = "left",
        franka_config: Optional[dict] = None,
        pos_scale: float = 1.0,
        # --- camera ---
        camera_path: Optional[str] = None,
        use_display: bool = True,
    ):
        hand_type = "Right" if "right" in config_path.lower() else "Left"

        # -- retargeting ------------------------------------------------------
        RetargetingConfig.set_default_urdf_dir(str(robot_dir))
        self.retargeting = RetargetingConfig.load_from_file(config_path).build()
        logger.info(f"Retargeting type: {self.retargeting.optimizer.retargeting_type}")

        # -- hand detector ----------------------------------------------------
        self.detector = SingleHandDetector(hand_type=hand_type, selfie=False)

        # -- xhand device -----------------------------------------------------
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
            self._hand_command.finger_command[i].mode = 3
        self._open_xhand(protocol, serial_port, baud_rate)

        # retargeting → xhand joint reordering
        self._retargeting_to_xhand = np.array([9, 10, 11, 0, 1, 2, 3, 4, 7, 8, 5, 6])

        # -- franka arm -------------------------------------------------------
        if franka_config is None:
            franka_config = FRANKA_ARM_CONFIG[franka_side]
        self.franka = FrankaPyArm(config=franka_config, use_gripper=False)
        self.wrist_tracker = WristTracker(franka=self.franka, pos_scale=pos_scale)

        # -- camera -----------------------------------------------------------
        self.use_display = use_display
        self.rs_pipeline = None
        self.rs_align = None
        self.rs_intrinsics = None
        self.cap = None
        self._open_camera(camera_path)

        logger.info("XHandFrankaTeleop initialized.")

    # -------------------------------------------------------------------------

    def _open_xhand(self, protocol, serial_port, baud_rate):
        if protocol == "EtherCAT":
            devs = self._device.enumerate_devices("EtherCAT")
            if not devs:
                raise RuntimeError("No EtherCAT devices found")
            rsp = self._device.open_ethercat(devs[0])
        elif protocol == "RS485":
            rsp = self._device.open_serial(serial_port, baud_rate)
        else:
            raise ValueError(f"Unknown protocol: {protocol}")
        if rsp.error_code != 0:
            raise RuntimeError(f"Failed to open xhand: {rsp.error_message}")
        hands = self._device.list_hands_id()
        if hands:
            self._hand_id = hands[0]
        logger.info(f"xhand opened, hand ID: {self._hand_id}")

    def _open_camera(self, camera_path):
        if camera_path is None:
            try:
                self.rs_pipeline, self.rs_align, self.rs_intrinsics = _open_realsense()
                logger.info("RealSense camera opened (colour + depth).")
                return
            except Exception as e:
                logger.warning(f"RealSense failed ({e}), falling back to OpenCV.")

        if camera_path is not None:
            self.cap = cv2.VideoCapture(camera_path)
        else:
            for idx in range(10):
                self.cap = cv2.VideoCapture(idx)
                if self.cap.isOpened():
                    logger.info(f"Opened /dev/video{idx}")
                    break
                self.cap.release()
            else:
                raise RuntimeError("No camera found")

    def _set_xhand_mode(self, mode: int):
        for i in range(12):
            self._hand_command.finger_command[i].mode = mode
        self._device.send_command(self._hand_id, self._hand_command)

    def _send_xhand_positions(self, qpos: np.ndarray):
        qpos_xhand = qpos[self._retargeting_to_xhand]
        for i in range(12):
            self._hand_command.finger_command[i].position = float(qpos_xhand[i])
        self._device.send_command(self._hand_id, self._hand_command)

    # -------------------------------------------------------------------------

    def run(self):
        print("\n" + "=" * 60)
        print("XHand + Franka Teleop")
        print("=" * 60)
        print("  Space : toggle Franka motion on/off")
        print("  r     : reset Franka reference position")
        print("  p     : toggle xhand powerless mode")
        print("  q     : quit")
        print("=" * 60 + "\n")

        self._set_xhand_mode(3)  # position control

        # Home the arm then start impedance — same as show_franka_retargeting.py
        print("Homing robot to initial position...")
        self.franka.reset_joints(duration=5, block=True)
        self.franka.start_impedance_control(
            use_smooth_teleop=True,
            cartesian_impedances=[400, 400, 400, 30, 30, 30],
        )

        # Move arm to a comfortable starting height (0.1 m in X, −0.1 m in Z)
        state = self.franka.get_state()
        start_pos = np.array(state["arm_pos"], dtype=np.float32)
        start_rot = FrankaPyArm._quat_to_rotation_matrix(state["arm_quat"])
        target_pos = start_pos.copy()
        target_pos[0] += 0.1
        target_pos[2] -= 0.1
        self.franka.send_pose_goal(
            {"translation": target_pos, "rotation": start_rot}, use_speed_limit=True
        )
        time.sleep(2.0)

        # Set tracker reference at the new pose
        self.wrist_tracker.reset_reference()
        logger.info(f"Arm ready at {self.wrist_tracker._last_target}")

        last_xhand_qpos = np.zeros(12)
        powerless = False
        fps_timer = time.time()
        frame_count = 0

        try:
            while True:
                # -- read frame -----------------------------------------------
                depth_frame = None
                img_w, img_h = 640, 480
                if self.rs_pipeline is not None:
                    frames = self.rs_pipeline.wait_for_frames()
                    aligned = self.rs_align.process(frames)
                    color_frame = aligned.get_color_frame()
                    depth_frame = aligned.get_depth_frame()
                    if not color_frame:
                        continue
                    bgr = np.asanyarray(color_frame.get_data())
                    img_h, img_w = bgr.shape[:2]
                else:
                    ok, bgr = self.cap.read()
                    if not ok:
                        continue
                    img_h, img_w = bgr.shape[:2]

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                # -- detect ---------------------------------------------------
                _, joint_pos, keypoint_2d, _ = self.detector.detect(rgb)

                if joint_pos is not None:
                    # -- xhand finger retargeting -----------------------------
                    ret_type = self.retargeting.optimizer.retargeting_type
                    indices = self.retargeting.optimizer.target_link_human_indices
                    if ret_type == "POSITION":
                        ref = joint_pos[indices, :]
                    else:
                        ref = joint_pos[indices[1], :] - joint_pos[indices[0], :]
                    qpos = self.retargeting.retarget(ref)
                    last_xhand_qpos = qpos
                    if not powerless:
                        self._send_xhand_positions(qpos)

                    # -- franka wrist control ---------------------------------
                    if depth_frame is not None:
                        wrist_3d = _get_wrist_3d_realsense(
                            keypoint_2d, depth_frame, img_w, img_h
                        )
                    else:
                        wrist_3d = None
                    if wrist_3d is None:
                        wrist_3d = _get_wrist_2d_fallback(keypoint_2d, img_w, img_h)

                    self.wrist_tracker.update(wrist_3d)

                else:
                    # keep-alive for xhand watchdog
                    if not powerless:
                        self._send_xhand_positions(last_xhand_qpos)
                    # reset so no jump when hand reappears
                    self.wrist_tracker.reset()

                # -- display --------------------------------------------------
                if self.use_display:
                    if keypoint_2d is not None:
                        bgr = self.detector.draw_skeleton_on_image(bgr, keypoint_2d, style="default")
                    frame_count += 1
                    if frame_count >= 30:
                        fps = frame_count / (time.time() - fps_timer)
                        fps_timer = time.time()
                        frame_count = 0
                        cv2.putText(bgr, f"FPS: {fps:.1f}", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    motion_str = "ON" if self.wrist_tracker.motion_enabled else "PAUSED"
                    hand_str = "POWERLESS" if powerless else "ACTIVE"
                    cv2.putText(bgr, f"Franka: {motion_str}  XHand: {hand_str}", (10, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.imshow("XHand + Franka Teleop", bgr)

                # -- keyboard -------------------------------------------------
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    self.wrist_tracker.motion_enabled = not self.wrist_tracker.motion_enabled
                    status = "ENABLED" if self.wrist_tracker.motion_enabled else "PAUSED"
                    logger.info(f"Franka motion {status}")
                elif key == ord("r"):
                    self.wrist_tracker.reset_reference()
                    logger.info("Franka reference reset to current pose")
                elif key == ord("p"):
                    powerless = not powerless
                    self._set_xhand_mode(0 if powerless else 3)
                    logger.info(f"xhand powerless: {powerless}")

        except KeyboardInterrupt:
            logger.info("Interrupted.")
        finally:
            self._cleanup()

    def _cleanup(self):
        logger.info("Cleaning up...")
        self._set_xhand_mode(0)
        time.sleep(0.3)
        self.franka.stop_impedance_control()
        self.franka.close()
        if self.rs_pipeline:
            self.rs_pipeline.stop()
        if self.cap:
            self.cap.release()
        self._device.close_device()
        cv2.destroyAllWindows()
        logger.info("Done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(
    robot_name: RobotName = RobotName.xhand,
    retargeting_type: RetargetingType = RetargetingType.dexpilot,
    hand_type: HandType = HandType.right,
    # xhand
    protocol: str = "EtherCAT",
    serial_port: str = "/dev/ttyUSB0",
    baud_rate: int = 3000000,
    kp: int = 100,
    kd: int = 0,
    tor_max: int = 300,
    # franka
    franka_side: str = "left",
    pos_scale: float = 1.0,
    # camera
    camera_path: Optional[str] = None,
    no_display: bool = False,
):
    """
    Teleop: xhand finger retargeting + Franka wrist control from a single camera.

    --franka-side left|right    which arm to use (matches constants.FRANKA_ARM_CONFIG)
    --pos-scale FLOAT           scale factor for wrist position deltas (default 1.0)
    --no-display                disable OpenCV window
    """
    config_path = get_default_config_path(robot_name, retargeting_type, hand_type)
    robot_dir = Path(__file__).parent.parent / "assets" / "robots" / "hands"

    teleop = XHandFrankaTeleop(
        config_path=str(config_path),
        robot_dir=str(robot_dir),
        protocol=protocol,
        serial_port=serial_port,
        baud_rate=baud_rate,
        kp=kp,
        kd=kd,
        tor_max=tor_max,
        franka_side=franka_side,
        pos_scale=pos_scale,
        camera_path=camera_path,
        use_display=not no_display,
    )

    teleop.run()


if __name__ == "__main__":
    tyro.cli(main)
