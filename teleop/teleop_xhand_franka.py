#!/usr/bin/env python3
"""
Teleop: XHand finger retargeting + Franka wrist control.

  - dex_retargeting + SingleHandDetector  → xhand finger commands
  - WristTracker                          → Franka arm Cartesian commands

Controls (OpenCV window must be focused):
  Space  toggle Franka motion on/off
  r      reset Franka reference position
  t      toggle rotation tracking on/off
  p      toggle xhand powerless mode
  q      quit
"""

import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tyro
from loguru import logger

# ── dex-retargeting ──────────────────────────────────────────────────────────
from dex_retargeting.constants import (
    RobotName, RetargetingType, HandType, get_default_config_path,
)
from dex_retargeting.retargeting_config import RetargetingConfig

# ── local modules ────────────────────────────────────────────────────────────
_EXAMPLE_DIR = Path(__file__).parent.parent / "example"
sys.path.append(str(_EXAMPLE_DIR / "vector_retargeting"))
sys.path.append(str(_EXAMPLE_DIR / "xhand"))
sys.path.append(str(_EXAMPLE_DIR))

from single_hand_detector import SingleHandDetector
from franka import FrankaPyArm, FRANKA_ARM_CONFIG
from hand_tracker import HandTrackerThread
from xhand_controller import XHandController
from wrist_tracker import WristTracker


def _open_realsense(fps: int = 30, serial: Optional[str] = None):
    """Open RealSense D435 colour + depth streams. Returns (pipeline, align) or raises.

    If *serial* is given, opens that specific device.
    Otherwise, auto-selects the first D435/D435i found.
    """
    import pyrealsense2 as rs
    ctx = rs.context()
    devices = ctx.query_devices()
    if not devices:
        raise RuntimeError("No RealSense devices found")

    if serial:
        target_serial = serial
        # Verify the requested serial is present
        found = any(d.get_info(rs.camera_info.serial_number) == serial for d in devices)
        if not found:
            raise RuntimeError(f"RealSense device with serial {serial!r} not found")
        logger.info(f"Connecting to RealSense serial={serial}")
    else:
        # Prefer D435 / D435i
        target_serial = None
        for d in devices:
            name = d.get_info(rs.camera_info.name)
            if "D435" in name:
                target_serial = d.get_info(rs.camera_info.serial_number)
                logger.info(f"Auto-selected RealSense D435: {name} (serial={target_serial})")
                break
        if target_serial is None:
            # Fall back to first available device
            d = devices[0]
            target_serial = d.get_info(rs.camera_info.serial_number)
            logger.warning(
                f"No D435 found; using {d.get_info(rs.camera_info.name)} (serial={target_serial})"
            )

    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(target_serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, fps)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
    pipeline.start(cfg)
    align = rs.align(rs.stream.color)
    return pipeline, align


class XHandFrankaTeleop:
    """Composes XHand finger retargeting and Franka wrist teleoperation."""

    def __init__(
        self,
        config_path: str,
        robot_dir: str,
        franka_side: str = "right",
        pos_scale: float = 1.0,
        track_rotation: bool = False,
        rot_scale: float = 1.0,
        protocol: str = "EtherCAT",
        serial_port: str = "/dev/ttyUSB0",
        baud_rate: int = 3000000,
        kp: int = 100,
        kd: int = 0,
        tor_max: int = 300,
        camera_path: Optional[str] = None,
        camera_serial: Optional[str] = None,
        use_display: bool = True,
        print_currents: bool = False,
        tactile_port: Optional[str] = None,
        tactile_baud: int = 2_000_000,
        tactile_threshold: float = 200.0,
        pinch_flexion_delay: float = 0.0,
    ):
        hand_type = "Right" if "right" in config_path.lower() else "Left"

        # Retargeting
        RetargetingConfig.set_default_urdf_dir(robot_dir)
        cfg = RetargetingConfig.load_from_file(config_path)
        self.tactile_torque_scale = float(cfg.tactile_torque_scale)
        self.retargeting = cfg.build()

        # Camera + background tracker thread
        capture, align = self._open_camera(camera_path, camera_serial)
        self._capture = capture
        detector = SingleHandDetector(hand_type=hand_type, selfie=False)
        self.tracker = HandTrackerThread(
            capture, detector, use_depth=(align is not None), align=align
        )

        # XHand
        self.xhand = XHandController(
            protocol=protocol, serial_port=serial_port, baud_rate=baud_rate,
            kp=kp, kd=kd, tor_max=tor_max,
        )
        self.xhand_kp = float(kp)  # cached for the DexForce τ_des → Δq inversion

        # Franka
        self.franka = FrankaPyArm(
            config=FRANKA_ARM_CONFIG[franka_side], side=franka_side, use_gripper=False
        )
        self.wrist_tracker = WristTracker(
            self.franka,
            pos_scale=pos_scale,
            track_rotation=track_rotation,
            rot_scale=rot_scale,
        )

        # Optional thumb tactile gate. When configured, pinches require tactile + geometric.
        self.tactile = None
        if tactile_port:
            from tactile_reader import ThumbTactileReader
            self.tactile = ThumbTactileReader(
                port=tactile_port, baud=tactile_baud, threshold=tactile_threshold
            )

        # Pinch onset delay for thumb flexion (rota_joint1, rota_joint2). On the rising edge
        # of any thumb-finger pinch, these joints are held at their pre-pinch values, then
        # linearly ramp toward the optimizer target over `pinch_flexion_delay` seconds.
        # The abduction (bend) joint is unaffected so it moves immediately. 0.0 disables.
        self.pinch_flexion_delay = float(pinch_flexion_delay)
        dof_names = list(self.retargeting.optimizer.robot.dof_joint_names)
        self.thumb_flex_idx = [
            i for i, n in enumerate(dof_names)
            if "thumb" in n.lower() and "rota_joint" in n.lower()
        ]
        self._pinch_t0: Optional[float] = None
        self._pre_pinch_flex: Optional[np.ndarray] = None
        self._prev_pinch_active: bool = False
        self._tactile_log_timer: float = 0.0
        # Closed-loop tactile-force controller (see XHandTeleop in teleop_xhand.py).
        self._tactile_q_offset: float = 0.0
        self._tactile_target_sum: float = 200.0
        self._tactile_ki: float = 5e-5
        self._tactile_q_offset_max: float = 0.5

        self.use_display = use_display
        self.print_currents = print_currents

    # ── Camera setup ──────────────────────────────────────────────────────────

    def _open_camera(self, camera_path, camera_serial: Optional[str] = None):
        if camera_path is None:
            try:
                pipeline, align = _open_realsense(serial=camera_serial)
                logger.info("RealSense opened (colour + depth)")
                return pipeline, align
            except Exception as e:
                logger.warning(f"RealSense failed ({e}), falling back to OpenCV")
        idx = int(camera_path) if (camera_path and camera_path.isdigit()) else (camera_path or 0)
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera: {camera_path}")
        logger.info(f"OpenCV camera opened: {idx}")
        return cap, None  # no align → no depth

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self):
        print("\n" + "=" * 60)
        print("XHand + Franka Teleop")
        print("  Space  toggle Franka motion on/off")
        print("  r      reset Franka reference")
        print("  t      toggle rotation tracking")
        print("  p      toggle xhand powerless")
        print("  c      recalibrate tactile sensor baseline (if --tactile-port set)")
        print("  q      quit")
        print("=" * 60 + "\n")

        # Home arm, start impedance, move to start pose
        self.xhand.set_mode(3)
        logger.info("Homing arm...")
        self.franka.reset_joints(duration=5, block=True)
        self.franka.start_impedance_control(
            use_smooth_teleop=True,
            cartesian_impedances=[400, 400, 400, 30, 30, 30],
        )
        state = self.franka.get_state()
        start_pos = np.array(state["arm_pos"], dtype=np.float32)
        start_rot = FrankaPyArm._quat_to_rotation_matrix(state["arm_quat"])
        start_pos[2] -= 0.3
        self.franka.send_pose_goal(
            {"translation": start_pos, "rotation": start_rot}, use_speed_limit=True
        )
        time.sleep(2.0)
        self.wrist_tracker.reset_reference()
        logger.info(f"Arm ready at {self.wrist_tracker._target_pos}")

        # Start background camera thread
        self.tracker.start()
        if self.tactile is not None:
            self.tactile.start()

        last_qpos = np.zeros(12)
        powerless = False
        fps_timer = time.time()
        frame_count = 0
        max_result_age = 0.5  # seconds — discard stale tracking results
        prev_hand_detected = False
        _log_timer = time.time()

        try:
            while True:
                joint_pos, wrist_rot, wrist_3d, ts = self.tracker.get_latest()
                hand_detected = (
                    ts is not None
                    and (time.monotonic() - ts) <= max_result_age
                    and joint_pos is not None
                    and wrist_3d is not None
                )

                # Log hand detection state transitions
                if hand_detected != prev_hand_detected:
                    logger.info(f"Hand {'DETECTED' if hand_detected else 'LOST'}")
                    prev_hand_detected = hand_detected

                if hand_detected:
                    # XHand finger retargeting
                    indices = self.retargeting.optimizer.target_link_human_indices
                    ret_type = self.retargeting.optimizer.retargeting_type
                    ref = (joint_pos[indices, :] if ret_type == "POSITION"
                           else joint_pos[indices[1]] - joint_pos[indices[0]])
                    # TEMP DISABLED: tactile gate on pinch detection. To re-enable,
                    # flip `if False:` back to `if self.tactile is not None:`.
                    if False:
                        self.retargeting.optimizer.set_tactile_thumb_contact(
                            self.tactile.is_in_contact()
                        )
                    last_qpos = self.retargeting.retarget(ref)

                    # Pinch flexion delay (see XHandTeleop in teleop_xhand.py for details).
                    opt = self.retargeting.optimizer
                    n_pairs = opt.num_fingers - 1
                    pinch_active = bool(opt.projected[:n_pairs].any())
                    # Auto-rebaseline the tactile sensor whenever NOT in pinch.
                    if self.tactile is not None and not pinch_active:
                        self.tactile.nudge_baseline()
                    if self.pinch_flexion_delay > 0.0 and self.thumb_flex_idx:
                        now_t = time.monotonic()
                        if pinch_active and not self._prev_pinch_active:
                            self._pinch_t0 = now_t
                            self._pre_pinch_flex = last_qpos[self.thumb_flex_idx].copy()
                        if pinch_active and self._pinch_t0 is not None:
                            elapsed = now_t - self._pinch_t0
                            ramp = min(elapsed / self.pinch_flexion_delay, 1.0)
                            last_qpos[self.thumb_flex_idx] = (
                                self._pre_pinch_flex * (1.0 - ramp)
                                + last_qpos[self.thumb_flex_idx] * ramp
                            )
                        self._prev_pinch_active = pinch_active

                    # Closed-loop tactile-force control (see teleop_xhand.py for details).
                    if not powerless:
                        if self.tactile is not None and pinch_active:
                            from xhand_controller import TACTILE_MODULATED_INDICES
                            sum_act = self.tactile.last_sum_activation()
                            error = self._tactile_target_sum - sum_act
                            self._tactile_q_offset += self._tactile_ki * error
                            self._tactile_q_offset = max(
                                0.0, min(self._tactile_q_offset, self._tactile_q_offset_max)
                            )
                            cur_pos = self.xhand.read_positions()
                            overrides = {
                                xi: float(cur_pos[xi]) + self._tactile_q_offset
                                for xi in TACTILE_MODULATED_INDICES
                            }
                            self.xhand.send_with_override(last_qpos, overrides)

                            now_dbg = time.time()
                            if now_dbg - self._tactile_log_timer >= 0.5:
                                parts = []
                                for xi, label in [(10, "thumb_p"), (11, "thumb_d"),
                                                  (1, "index_p"), (2, "index_d")]:
                                    if xi in overrides:
                                        qc = float(cur_pos[xi])
                                        qg = overrides[xi]
                                        parts.append(
                                            f"{label}: q_cur={qc:.3f} q_goal={qg:.3f}"
                                        )
                                logger.info(
                                    f"[tactile] sum={sum_act:6.0f} target={self._tactile_target_sum:.0f} "
                                    f"err={error:+6.0f} Δq={self._tactile_q_offset:+.3f}  "
                                    + " | ".join(parts)
                                )
                                self._tactile_log_timer = now_dbg
                        else:
                            # Reset the integrator outside of pinch.
                            self._tactile_q_offset = 0.0
                            self.xhand.send(last_qpos)

                    # Periodic qpos / current print (every 2 s)
                    now = time.time()
                    if now - _log_timer >= 2.0:
                        qstr = "[" + ", ".join(f"{v:.2f}" for v in last_qpos) + "]"
                        logger.debug(f"xhand qpos: {qstr}")
                        if self.print_currents:
                            xhand_torques = self.xhand.read_torques()
                            tstr = "[" + ", ".join(f"{v:.1f}" for v in xhand_torques) + "]"
                            logger.info(f"xhand torques: {tstr}")
                            try:
                                franka_torques = self.franka.get_joint_torques()
                                fstr = "[" + ", ".join(f"{v:.2f}" for v in franka_torques) + "]"
                                logger.info(f"franka torques: {fstr}")
                            except Exception as e:
                                logger.warning(f"franka torque read failed: {e}")
                        _log_timer = now

                    # Franka wrist control
                    self.wrist_tracker.update(wrist_3d, wrist_rot)
                else:
                    if not powerless:
                        self.xhand.send(last_qpos)  # keep-alive
                    self.wrist_tracker.reset()

                # Display
                if self.use_display:
                    img, kp2d, _ = self.tracker.get_latest_vis()
                    if img is not None:
                        vis = img.copy()
                        if kp2d is not None:
                            vis = self.tracker.detector.draw_skeleton_on_image(
                                vis, kp2d, style="default"
                            )
                        frame_count += 1
                        fps = frame_count / max(time.time() - fps_timer, 1e-3)
                        motion = "ON" if self.wrist_tracker.motion_enabled else "PAUSED"
                        rot = "ROT:ON" if self.wrist_tracker.track_rotation else "ROT:OFF"
                        hand_str = "XHAND:OFF" if powerless else "XHAND:ON"
                        hand_vis = "HAND:ON" if hand_detected else "HAND:OFF"
                        cv2.putText(
                            vis,
                            f"Franka:{motion}  {rot}  {hand_str}  {hand_vis}  FPS:{fps:.0f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
                        )
                        cv2.imshow("XHand + Franka Teleop", vis)

                    # Tactile heatmap + rolling time-series plot (separate window).
                    if self.tactile is not None:
                        from tactile_reader import render_tactile_heatmap
                        act = self.tactile.last_activation()
                        if act is not None:
                            cv2.imshow(
                                "Tactile",
                                render_tactile_heatmap(
                                    act,
                                    self.tactile.last_sum_activation(),
                                    self.tactile.is_in_contact(),
                                    history=self.tactile.history(),
                                    threshold=self.tactile.threshold,
                                ),
                            )

                # Keyboard
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    self.wrist_tracker.motion_enabled = not self.wrist_tracker.motion_enabled
                    s = "ENABLED" if self.wrist_tracker.motion_enabled else "PAUSED"
                    logger.info(f"Franka motion {s}")
                elif key == ord("r"):
                    self.wrist_tracker.reset_reference()
                    logger.info("Franka reference reset")
                elif key == ord("t"):
                    self.wrist_tracker.toggle_rotation()
                elif key == ord("p"):
                    powerless = not powerless
                    self.xhand.set_mode(0 if powerless else 3)
                    logger.info(f"XHand powerless: {powerless}")
                elif key == ord("c") and self.tactile is not None:
                    self.tactile.request_recalibration()

        except KeyboardInterrupt:
            logger.info("Interrupted")
        finally:
            self._cleanup()

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def _cleanup(self):
        logger.info("Cleaning up...")
        self.tracker.stop()
        if self.tactile is not None:
            self.tactile.stop()
        self.xhand.close()
        self.franka.stop_impedance_control()
        self.franka.close()
        try:
            import pyrealsense2 as rs
            if isinstance(self._capture, rs.pipeline):
                self._capture.stop()
            else:
                self._capture.release()
        except Exception:
            self._capture.release()
        cv2.destroyAllWindows()
        logger.info("Done.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main(
    robot_name: RobotName = RobotName.xhand,
    retargeting_type: RetargetingType = RetargetingType.dexpilot,
    hand_type: HandType = HandType.right,
    franka_side: str = "left",
    pos_scale: float = 1.0,
    track_rotation: bool = False,
    rot_scale: float = 1.0,
    protocol: str = "EtherCAT",
    serial_port: str = "/dev/ttyUSB0",
    baud_rate: int = 3000000,
    kp: int = 100,
    kd: int = 0,
    tor_max: int = 300,
    camera_path: Optional[str] = None,
    camera_serial: Optional[str] = None,
    no_display: bool = False,
    print_currents: bool = False,
    tactile_port: Optional[str] = None,
    tactile_baud: int = 2_000_000,
    tactile_threshold: float = 200.0,
    pinch_flexion_delay: float = 0.0,
):
    """XHand finger + Franka wrist teleoperation from a single camera."""
    config_path = get_default_config_path(robot_name, retargeting_type, hand_type)
    robot_dir = Path(__file__).parent.parent / "assets" / "robots" / "hands"

    XHandFrankaTeleop(
        config_path=str(config_path),
        robot_dir=str(robot_dir),
        franka_side=franka_side,
        pos_scale=pos_scale,
        track_rotation=track_rotation,
        rot_scale=rot_scale,
        protocol=protocol,
        serial_port=serial_port,
        baud_rate=baud_rate,
        kp=kp,
        kd=kd,
        tor_max=tor_max,
        camera_path=camera_path,
        camera_serial=camera_serial,
        use_display=not no_display,
        print_currents=print_currents,
        tactile_port=tactile_port,
        tactile_baud=tactile_baud,
        tactile_threshold=tactile_threshold,
        pinch_flexion_delay=pinch_flexion_delay,
    ).run()


if __name__ == "__main__":
    tyro.cli(main)
