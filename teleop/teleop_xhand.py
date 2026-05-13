#!/usr/bin/env python3
"""
Teleop: XHand finger retargeting only (no arm movement).

  - dex_retargeting + SingleHandDetector  → xhand finger commands

Controls (OpenCV window must be focused):
  p      toggle xhand powerless mode
  q      quit

Example usage:
  # Auto-detect camera (prefers D435, falls back to D415)
  python teleop/teleop_xhand.py

  # Force D415 (or D435) by model
  python teleop/teleop_xhand.py --camera-model D415
  python teleop/teleop_xhand.py --camera-model D435

  # Pin a specific RealSense by serial (overrides model/auto)
  python teleop/teleop_xhand.py --camera-serial 134322071848

  # Use a plain OpenCV camera (/dev/video2) instead of RealSense
  python teleop/teleop_xhand.py --camera-path 2

  # Left hand on a custom serial port, no display window
  python teleop/teleop_xhand.py --hand-type left --serial-port /dev/ttyUSB1 --no-display

  # Print xhand torques periodically for debugging
  python teleop/teleop_xhand.py --print-currents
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
from hand_tracker import HandTrackerThread
from xhand_controller import XHandController


def _open_realsense(fps: int = 30, serial: Optional[str] = None, model: Optional[str] = None):
    """Open RealSense colour + depth streams. Returns (pipeline, align) or raises.

    Selection priority:
      1. *serial* — open that exact device.
      2. *model* (e.g. "D435", "D415") — open the first device of that model.
      3. Auto — prefer D435, fall back to D415, else first available.
    """
    import pyrealsense2 as rs
    ctx = rs.context()
    devices = ctx.query_devices()
    if not devices:
        raise RuntimeError("No RealSense devices found")

    if serial:
        target_serial = serial
        found = any(d.get_info(rs.camera_info.serial_number) == serial for d in devices)
        if not found:
            raise RuntimeError(f"RealSense device with serial {serial!r} not found")
        logger.info(f"Connecting to RealSense serial={serial}")
    elif model:
        target_serial = None
        for d in devices:
            name = d.get_info(rs.camera_info.name)
            if model.upper() in name.upper():
                target_serial = d.get_info(rs.camera_info.serial_number)
                logger.info(f"Selected RealSense {model}: {name} (serial={target_serial})")
                break
        if target_serial is None:
            raise RuntimeError(f"No RealSense {model} device found")
    else:
        target_serial = None
        for preferred in ("D435", "D415"):
            for d in devices:
                name = d.get_info(rs.camera_info.name)
                if preferred in name:
                    target_serial = d.get_info(rs.camera_info.serial_number)
                    logger.info(
                        f"Auto-selected RealSense {preferred}: {name} (serial={target_serial})"
                    )
                    break
            if target_serial is not None:
                break
        if target_serial is None:
            d = devices[0]
            target_serial = d.get_info(rs.camera_info.serial_number)
            logger.warning(
                f"No D435/D415 found; using {d.get_info(rs.camera_info.name)} (serial={target_serial})"
            )

    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(target_serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, fps)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
    pipeline.start(cfg)
    align = rs.align(rs.stream.color)
    return pipeline, align


class XHandTeleop:
    """XHand finger retargeting only."""

    def __init__(
        self,
        config_path: str,
        robot_dir: str,
        protocol: str = "EtherCAT",
        serial_port: str = "/dev/ttyUSB0",
        baud_rate: int = 3000000,
        kp: int = 100,
        kd: int = 0,
        tor_max: int = 300,
        camera_path: Optional[str] = None,
        camera_serial: Optional[str] = None,
        camera_model: Optional[str] = None,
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
        capture, align = self._open_camera(camera_path, camera_serial, camera_model)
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
        # Closed-loop tactile-force controller: drives tactile-sum toward a setpoint
        # by accumulating a position-goal offset Δq for the modulated flexion joints.
        # Tuning: smaller k_i is slower/calmer; larger is faster but can oscillate.
        # Reset to 0 every frame the system is NOT in pinch.
        self._tactile_q_offset: float = 0.0
        self._tactile_target_sum: float = 200.0
        self._tactile_ki: float = 5e-5
        self._tactile_q_offset_max: float = 0.5  # rad; safety clamp

        self.use_display = use_display
        self.print_currents = print_currents

    # ── Camera setup ──────────────────────────────────────────────────────────

    def _open_camera(self, camera_path, camera_serial: Optional[str] = None,
                     camera_model: Optional[str] = None):
        if camera_path is None:
            try:
                pipeline, align = _open_realsense(serial=camera_serial, model=camera_model)
                logger.info("RealSense opened (colour + depth)")
                return pipeline, align
            except Exception as e:
                logger.warning(f"RealSense failed ({e}), falling back to OpenCV")
        idx = int(camera_path) if (camera_path and camera_path.isdigit()) else (camera_path or 0)
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera: {camera_path}")
        logger.info(f"OpenCV camera opened: {idx}")
        return cap, None

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self):
        print("\n" + "=" * 60)
        print("XHand Teleop (hand only)")
        print("  p      toggle xhand powerless")
        print("  c      recalibrate tactile sensor baseline (if --tactile-port set)")
        print("  q      quit")
        print("=" * 60 + "\n")

        self.xhand.set_mode(3)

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

                    # Pinch flexion delay: on rising edge, snapshot pre-pinch flexion;
                    # while ramp is active, blend held -> optimizer target.
                    opt = self.retargeting.optimizer
                    n_pairs = opt.num_fingers - 1
                    pinch_active = bool(opt.projected[:n_pairs].any())
                    # Auto-rebaseline the tactile sensor whenever NOT in pinch, so
                    # drift / residual pre-load is treated as zero. The baseline is
                    # frozen during pinch so a real contact shows up cleanly.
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

                    # Closed-loop tactile-force control: drive the tactile sum toward
                    # `_tactile_target_sum` by integrating the position-goal offset.
                    if not powerless:
                        if self.tactile is not None and pinch_active:
                            from xhand_controller import TACTILE_MODULATED_INDICES
                            sum_act = self.tactile.last_sum_activation()
                            error = self._tactile_target_sum - sum_act
                            self._tactile_q_offset += self._tactile_ki * error
                            # Don't pull away from pinch; clamp to a safety max.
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
                        _log_timer = now
                else:
                    if not powerless:
                        self.xhand.send(last_qpos)  # keep-alive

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
                        hand_str = "XHAND:OFF" if powerless else "XHAND:ON"
                        hand_vis = "HAND:ON" if hand_detected else "HAND:OFF"
                        cv2.putText(
                            vis,
                            f"{hand_str}  {hand_vis}  FPS:{fps:.0f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
                        )
                        cv2.imshow("XHand Teleop", vis)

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
    protocol: str = "EtherCAT",
    serial_port: str = "/dev/ttyUSB0",
    baud_rate: int = 3000000,
    kp: int = 100,
    kd: int = 0,
    tor_max: int = 300,
    camera_path: Optional[str] = None,
    camera_serial: Optional[str] = None,
    camera_model: Optional[str] = None,
    no_display: bool = False,
    print_currents: bool = False,
    tactile_port: Optional[str] = None,
    tactile_baud: int = 2_000_000,
    tactile_threshold: float = 200.0,
    pinch_flexion_delay: float = 0.0,
):
    """XHand finger teleoperation from a single camera (no arm movement)."""
    config_path = get_default_config_path(robot_name, retargeting_type, hand_type)
    robot_dir = Path(__file__).parent.parent / "assets" / "robots" / "hands"

    XHandTeleop(
        config_path=str(config_path),
        robot_dir=str(robot_dir),
        protocol=protocol,
        serial_port=serial_port,
        baud_rate=baud_rate,
        kp=kp,
        kd=kd,
        tor_max=tor_max,
        camera_path=camera_path,
        camera_serial=camera_serial,
        camera_model=camera_model,
        use_display=not no_display,
        print_currents=print_currents,
        tactile_port=tactile_port,
        tactile_baud=tactile_baud,
        tactile_threshold=tactile_threshold,
        pinch_flexion_delay=pinch_flexion_delay,
    ).run()


if __name__ == "__main__":
    tyro.cli(main)
