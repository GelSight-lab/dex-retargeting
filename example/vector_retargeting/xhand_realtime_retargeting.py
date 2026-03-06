#!/usr/bin/env python3
"""
Real-time retargeting from camera to physical xhand hardware.
Based on show_realtime_retargeting.py but controls actual xhand instead of simulation.
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../xhand'))

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tyro
from loguru import logger

from dex_retargeting.constants import (
    RobotName,
    RetargetingType,
    HandType,
    get_default_config_path,
)
from dex_retargeting.retargeting_config import RetargetingConfig
from single_hand_detector import SingleHandDetector
from xhand_controller import xhand_control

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
        use_camera: bool = True,
        camera_path: Optional[str] = None,
    ):
        """
        Initialize real-time retargeting to xhand hardware.

        Args:
            config_path: Path to retargeting config file
            robot_dir: Path to robot URDF directory
            hand_id: XHand device ID
            protocol: Communication protocol ('EtherCAT' or 'RS485')
            serial_port: Serial port for RS485
            baud_rate: Baud rate for RS485
            kp: Position control gain
            kd: Derivative control gain
            tor_max: Maximum torque
            use_camera: Whether to show camera feed
            camera_path: Path to camera device (None for default)
        """
        # Setup retargeting
        RetargetingConfig.set_default_urdf_dir(str(robot_dir))
        logger.info(f"Loading retargeting config from {config_path}")
        self.retargeting = RetargetingConfig.load_from_file(config_path).build()

        # Log which optimizer is being used
        optimizer_type = self.retargeting.optimizer.__class__.__name__
        logger.info(f"✓ Using optimizer: {optimizer_type}")
        logger.info(f"✓ Retargeting type: {self.retargeting.optimizer.retargeting_type}")

        # Setup hand detector
        hand_type = "Right" if "right" in config_path.lower() else "Left"
        logger.info(f"Initializing hand detector for {hand_type} hand")
        self.detector = SingleHandDetector(hand_type=hand_type, selfie=False)

        # Setup xhand device
        logger.info(f"Initializing xhand device with {protocol}")
        self._hand_id = hand_id
        self._device = xhand_control.XHandControl()
        self._hand_command = xhand_control.HandCommand_t()

        # Initialize hand command with control parameters
        for i in range(12):
            self._hand_command.finger_command[i].id = i
            self._hand_command.finger_command[i].kp = int(kp)
            self._hand_command.finger_command[i].ki = 0
            self._hand_command.finger_command[i].kd = int(kd)
            self._hand_command.finger_command[i].position = 0.0
            self._hand_command.finger_command[i].tor_max = int(tor_max)
            self._hand_command.finger_command[i].mode = 3  # Position mode

        # Open xhand device
        self._open_device(protocol, serial_port, baud_rate)

        # Setup joint reordering
        # Retargeting output order: [index_bend, index1, index2, mid1, mid2, pinky1, pinky2, ring1, ring2, thumb_bend, thumb1, thumb2]
        # XHand command order: [thumb_bend, thumb1, thumb2, index_bend, index1, index2, mid1, mid2, ring1, ring2, pinky1, pinky2]
        self.retargeting_to_xhand = np.array([9, 10, 11, 0, 1, 2, 3, 4, 7, 8, 5, 6])
        logger.info(f"Joint reordering mapping: {self.retargeting_to_xhand}")

        # Setup camera
        self.use_camera = use_camera
        self.cap = None
        self.rs_pipeline = None

        if camera_path is None:
            # Try RealSense D435 first
            try:
                import pyrealsense2 as rs

                ctx = rs.context()
                devices = ctx.query_devices()
                d435 = None
                for dev in devices:
                    if "D435" in dev.get_info(rs.camera_info.name):
                        d435 = dev
                        break

                if d435 is not None:
                    logger.info("Found RealSense D435 camera")
                    self.rs_pipeline = rs.pipeline()
                    config = rs.config()
                    config.enable_device(d435.get_info(rs.camera_info.serial_number))
                    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
                    self.rs_pipeline.start(config)
                    logger.info("✓ RealSense D435 initialized")
                else:
                    raise RuntimeError("No D435 found")

            except Exception as e:
                logger.warning(f"RealSense error: {e}. Trying OpenCV VideoCapture...")
                self.rs_pipeline = None

                # Try different video devices
                for device_id in range(10):
                    self.cap = cv2.VideoCapture(device_id)
                    if self.cap.isOpened():
                        logger.info(f"✓ Opened camera at /dev/video{device_id}")
                        break
                    self.cap.release()
                else:
                    raise RuntimeError("Failed to open any camera device")
        else:
            self.cap = cv2.VideoCapture(camera_path)
            if not self.cap.isOpened():
                raise RuntimeError(f"Failed to open camera at {camera_path}")
            logger.info(f"✓ Opened camera at {camera_path}")

        logger.info("✓ Initialization complete")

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

        logger.info(f"✓ XHand device opened successfully")

        # Get hand ID
        hands = self._device.list_hands_id()
        if hands:
            self._hand_id = hands[0]
            logger.info(f"✓ Found hand ID: {self._hand_id}")

    def send_positions(self, qpos: np.ndarray) -> bool:
        """
        Send joint positions to xhand.

        Args:
            qpos: Joint positions array (12 values in radians) in retargeting order

        Returns:
            True if command sent successfully
        """
        if len(qpos) != 12:
            logger.error(f"Expected 12 joint positions, got {len(qpos)}")
            return False

        # Reorder from retargeting order to xhand command order
        qpos_xhand = qpos[self.retargeting_to_xhand]

        # Update command with new positions
        for i in range(12):
            self._hand_command.finger_command[i].position = float(qpos_xhand[i])

        # Send command
        error_struct = self._device.send_command(self._hand_id, self._hand_command)
        if error_struct.error_code != 0:
            logger.warning(f"send_command error: {error_struct.error_message}")
            return False

        return True

    def set_mode(self, mode: int) -> bool:
        """
        Set xhand control mode.

        Args:
            mode: 0 (powerless), 3 (position), 5 (powerful)

        Returns:
            True if mode set successfully
        """
        for i in range(12):
            self._hand_command.finger_command[i].mode = mode

        error_struct = self._device.send_command(self._hand_id, self._hand_command)
        if error_struct.error_code != 0:
            logger.error(f"set_mode error: {error_struct.error_message}")
            return False

        logger.info(f"✓ Set hand mode to {mode}")
        return True

    def run(self):
        """Run the real-time retargeting loop."""
        logger.info("Starting real-time retargeting. Press 'q' to quit.")
        logger.info("Press 'p' to toggle powerless mode.")

        # Set to position control mode
        self.set_mode(mode=3)

        fps_timer = time.time()
        frame_count = 0
        powerless_mode = False
        last_qpos = np.zeros(12)  # Track last valid position for keep-alive

        try:
            while True:
                # Read camera frame
                if self.rs_pipeline is not None:
                    # RealSense camera
                    frames = self.rs_pipeline.wait_for_frames()
                    color_frame = frames.get_color_frame()
                    if not color_frame:
                        logger.warning("Failed to get RealSense color frame")
                        continue
                    bgr = np.asanyarray(color_frame.get_data())
                else:
                    # OpenCV camera
                    success, bgr = self.cap.read()
                    if not success:
                        logger.warning("Failed to read camera frame")
                        continue

                # Convert to RGB for MediaPipe
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                # Detect hand
                _, joint_pos, keypoint_2d, _ = self.detector.detect(rgb)

                # Process retargeting if hand detected
                if joint_pos is not None:
                    retargeting_type = self.retargeting.optimizer.retargeting_type
                    indices = self.retargeting.optimizer.target_link_human_indices

                    if retargeting_type == "POSITION":
                        ref_value = joint_pos[indices, :]
                    else:
                        origin_indices = indices[0, :]
                        task_indices = indices[1, :]
                        ref_value = joint_pos[task_indices, :] - joint_pos[origin_indices, :]

                    # Compute retargeted joint positions
                    qpos = self.retargeting.retarget(ref_value)
                    last_qpos = qpos  # Update last valid position

                    # Reorder for xhand and print
                    qpos_xhand = qpos[self.retargeting_to_xhand]
                    qpos_str = '[' + ', '.join([f'{x:.2f}' for x in qpos_xhand]) + ']'
                    print(f"XHand command positions (rad): {qpos_str}")

                    # Send to xhand hardware
                    if not powerless_mode:
                        self.send_positions(qpos)
                else:
                    # Hand not detected - send last known position as keep-alive
                    # This prevents xhand watchdog timeout
                    if not powerless_mode:
                        self.send_positions(last_qpos)

                # Display camera feed with skeleton overlay
                if self.use_camera:
                    if keypoint_2d is not None:
                        bgr = self.detector.draw_skeleton_on_image(bgr, keypoint_2d, style="default")

                    # Calculate and display FPS
                    frame_count += 1
                    if frame_count >= 30:
                        elapsed = time.time() - fps_timer
                        fps = frame_count / elapsed
                        frame_count = 0
                        fps_timer = time.time()
                    else:
                        fps = 0

                    if fps > 0:
                        cv2.putText(bgr, f"FPS: {fps:.1f}", (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    mode_text = "POWERLESS" if powerless_mode else "ACTIVE"
                    cv2.putText(bgr, f"Mode: {mode_text}", (10, 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    cv2.imshow("XHand Realtime Retargeting", bgr)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Quit requested")
                    break
                elif key == ord('p'):
                    powerless_mode = not powerless_mode
                    mode = 0 if powerless_mode else 3
                    self.set_mode(mode)
                    logger.info(f"Toggled powerless mode: {powerless_mode}")

        except KeyboardInterrupt:
            logger.info("Interrupted by user")

        finally:
            self.cleanup()

    def cleanup(self):
        """Clean up resources."""
        logger.info("Cleaning up...")

        # Set to powerless mode before closing
        logger.info("Setting hand to powerless mode")
        self.set_mode(mode=0)
        time.sleep(0.5)

        # Release camera
        if self.rs_pipeline is not None:
            self.rs_pipeline.stop()
        if self.cap is not None:
            self.cap.release()

        # Close OpenCV windows
        cv2.destroyAllWindows()

        # Close xhand device
        self._device.close_device()
        logger.info("✓ Cleanup complete")


def main(
    robot_name: RobotName = RobotName.xhand,
    retargeting_type: RetargetingType = RetargetingType.dexpilot,
    hand_type: HandType = HandType.right,
    camera_path: Optional[str] = None,
    protocol: str = "EtherCAT",
    serial_port: str = "/dev/ttyUSB0",
    baud_rate: int = 3000000,
    kp: int = 100,
    kd: int = 0,
    tor_max: int = 300,
    no_display: bool = False,
):
    """
    Real-time retargeting from camera to physical xhand hardware.

    Args:
        robot_name: Robot identifier (should be 'xhand')
        retargeting_type: Type of retargeting algorithm
        hand_type: Which hand to track ('left' or 'right')
        camera_path: Camera device path (None for default)
        protocol: XHand communication protocol ('EtherCAT' or 'RS485')
        serial_port: Serial port for RS485
        baud_rate: Baud rate for RS485
        kp: Position control gain (default 100)
        kd: Derivative control gain (default 0)
        tor_max: Maximum torque (default 300)
        no_display: Disable camera display window
    """
    # Get retargeting config path
    config_path = get_default_config_path(robot_name, retargeting_type, hand_type)
    robot_dir = Path(__file__).absolute().parent.parent.parent / "assets" / "robots" / "hands"

    logger.info(f"Starting XHand real-time retargeting")
    logger.info(f"  Robot: {robot_name}")
    logger.info(f"  Retargeting type: {retargeting_type}")
    logger.info(f"  Hand type: {hand_type}")
    logger.info(f"  Protocol: {protocol}")
    logger.info(f"  Control gains: kp={kp}, kd={kd}, tor_max={tor_max}")

    # # Check if left hand is requested for xhand (not supported)
    # if robot_name == RobotName.xhand and hand_type == HandType.left:
    #     logger.error("XHand only supports right-hand configuration.")
    #     logger.error("Please use --hand-type right")
    #     return

    # Create and run retargeting system
    retargeting_system = XHandRealtimeRetargeting(
        config_path=str(config_path),
        robot_dir=str(robot_dir),
        hand_id=0,
        protocol=protocol,
        serial_port=serial_port,
        baud_rate=baud_rate,
        kp=kp,
        kd=kd,
        tor_max=tor_max,
        use_camera=not no_display,
        camera_path=camera_path,
    )

    retargeting_system.run()

    logger.info("Done!")


if __name__ == "__main__":
    tyro.cli(main)
