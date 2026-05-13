#!/usr/bin/env python3
"""
Real-time xhand retargeting: hardware control + simultaneous simulation viewer.

Two processes:
  Producer  — captures camera frames → multiprocessing.Queue
  Consumer  — detection + retargeting → xhand hardware  +  sapien sim viewer
"""
import sys
import os
import multiprocessing
import time
from pathlib import Path
from queue import Empty
from typing import Optional

import cv2
import numpy as np
import sapien
import tyro
from loguru import logger
from sapien.asset import create_dome_envmap
from sapien.utils import Viewer

# ── path setup ────────────────────────────────────────────────────────────────
_HERE = Path(__file__).parent
sys.path.append(str(_HERE))                             # single_hand_detector
sys.path.append(str(_HERE.parent / "xhand"))            # xhand examples

from dex_retargeting.constants import (
    RobotName, RetargetingType, HandType, get_default_config_path,
)
from dex_retargeting.retargeting_config import RetargetingConfig
from single_hand_detector import SingleHandDetector


# ── helpers ───────────────────────────────────────────────────────────────────

def _build_sapien_scene(config_path: str):
    """Return (viewer, robot, retargeting_to_sapien_idx, retargeting)."""
    sapien.render.set_viewer_shader_dir("default")
    sapien.render.set_camera_shader_dir("default")

    config = RetargetingConfig.load_from_file(config_path)
    retargeting = config.build()

    scene = sapien.Scene()
    render_mat = sapien.render.RenderMaterial()
    render_mat.base_color = [0.06, 0.08, 0.12, 1]
    render_mat.metallic = 0.0
    render_mat.roughness = 0.9
    render_mat.specular = 0.8
    scene.add_ground(-0.2, render_material=render_mat, render_half_size=[1000, 1000])

    scene.add_directional_light(np.array([1, 1, -1]), np.array([3, 3, 3]))
    scene.add_point_light(np.array([2, 2, 2]), np.array([2, 2, 2]), shadow=False)
    scene.add_point_light(np.array([2, -2, 2]), np.array([2, 2, 2]), shadow=False)
    scene.set_environment_map(
        create_dome_envmap(sky_color=[0.2, 0.2, 0.2], ground_color=[0.2, 0.2, 0.2])
    )
    scene.add_area_light_for_ray_tracing(
        sapien.Pose([2, 1, 2], [0.707, 0, 0.707, 0]), np.array([1, 1, 1]), 5, 5
    )

    cam = scene.add_camera(name="Cheese!", width=600, height=600, fovy=1, near=0.1, far=10)
    cam.set_local_pose(sapien.Pose([0.50, 0, 0.0], [0, 0, 0, -1]))

    viewer = Viewer()
    viewer.set_scene(scene)
    viewer.control_window.show_origin_frame = False
    viewer.control_window.move_speed = 0.01
    viewer.control_window.toggle_camera_lines(False)
    viewer.set_camera_pose(cam.get_local_pose())

    loader = scene.create_urdf_loader()
    filepath = Path(config.urdf_path)
    robot_name = filepath.stem
    loader.load_multiple_collisions_from_file = True

    _scales = {"ability": 1.5, "dclaw": 1.25, "allegro": 1.4, "shadow": 0.9,
               "bhand": 1.5, "leap": 1.4, "svh": 1.5, "xhand": 1.1, "bidexhand": 1.0}
    for key, scale in _scales.items():
        if key in robot_name:
            loader.scale = scale
            break

    glb_path = str(filepath).replace(".urdf", "_glb.urdf") if "glb" not in robot_name else str(filepath)
    robot = loader.load(glb_path)

    _poses = {"ability": -0.15, "shadow": -0.2, "dclaw": -0.15, "allegro": -0.05,
              "bhand": -0.2, "leap": -0.15, "svh": -0.13, "xhand": -0.15}
    for key, z in _poses.items():
        if key in robot_name:
            robot.set_pose(sapien.Pose([0, 0, z]))
            break

    sapien_joint_names = [j.get_name() for j in robot.get_active_joints()]
    retargeting_to_sapien = np.array(
        [retargeting.joint_names.index(n) for n in sapien_joint_names]
    ).astype(int)

    return viewer, robot, retargeting_to_sapien, retargeting


def _open_xhand(protocol: str, serial_port: str, baud_rate: int,
                kp: int, kd: int, tor_max: int):
    """Open xhand device and return (device, hand_command, hand_id)."""
    from xhand_controller import xhand_control

    device = xhand_control.XHandControl()
    cmd = xhand_control.HandCommand_t()

    for i in range(12):
        cmd.finger_command[i].id = i
        cmd.finger_command[i].kp = kp
        cmd.finger_command[i].ki = 0
        cmd.finger_command[i].kd = kd
        cmd.finger_command[i].position = 0.0
        cmd.finger_command[i].tor_max = tor_max
        cmd.finger_command[i].mode = 3

    if protocol == "EtherCAT":
        devs = device.enumerate_devices("EtherCAT")
        if not devs:
            raise RuntimeError("No EtherCAT devices found")
        rsp = device.open_ethercat(devs[0])
    elif protocol == "RS485":
        rsp = device.open_serial(serial_port, baud_rate)
    else:
        raise ValueError(f"Unknown protocol: {protocol!r}")

    if rsp.error_code != 0:
        raise RuntimeError(f"Failed to open xhand: {rsp.error_message}")

    hands = device.list_hands_id()
    hand_id = hands[0] if hands else 0
    logger.info(f"XHand opened, hand ID: {hand_id}")
    return device, cmd, hand_id


# Retargeting output order → xhand motor order
_RETARGETING_TO_XHAND = np.array([9, 10, 11, 0, 1, 2, 3, 4, 7, 8, 5, 6])


# ── consumer process ──────────────────────────────────────────────────────────

def run_retarget_and_control(
    queue: multiprocessing.Queue,
    config_path: str,
    robot_dir: str,
    protocol: str,
    serial_port: str,
    baud_rate: int,
    kp: int,
    kd: int,
    tor_max: int,
):
    """Main worker: detection → retargeting → xhand hardware + sapien viewer."""
    RetargetingConfig.set_default_urdf_dir(robot_dir)

    hand_type = "Right" if "right" in config_path.lower() else "Left"
    detector = SingleHandDetector(hand_type=hand_type, selfie=False)

    # Sapien sim
    viewer, robot, retargeting_to_sapien, retargeting = _build_sapien_scene(config_path)

    # xhand hardware
    device, cmd, hand_id = _open_xhand(protocol, serial_port, baud_rate, kp, kd, tor_max)

    retargeting_type = retargeting.optimizer.retargeting_type
    indices = retargeting.optimizer.target_link_human_indices

    last_qpos = np.zeros(12)
    powerless = False

    logger.info("Ready. Press 'p' in the camera window to toggle powerless mode, 'q' to quit.")

    try:
        while True:
            # Get camera frame
            try:
                bgr = queue.get(timeout=5)
            except Empty:
                logger.error("No camera frame received in 5 s — check camera.")
                break

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            _, joint_pos, kp2d, _ = detector.detect(rgb)

            if joint_pos is not None:
                if retargeting_type == "POSITION":
                    ref_value = joint_pos[indices, :]
                else:
                    ref_value = joint_pos[indices[1], :] - joint_pos[indices[0], :]

                qpos = retargeting.retarget(ref_value)
                last_qpos = qpos

                # Update simulation
                robot.set_qpos(qpos[retargeting_to_sapien])

                # Send to hardware
                if not powerless:
                    qpos_xhand = qpos[_RETARGETING_TO_XHAND]
                    for i in range(12):
                        cmd.finger_command[i].position = float(qpos_xhand[i])
                    device.send_command(hand_id, cmd)
            else:
                # Keep-alive: re-send last known positions
                if not powerless:
                    device.send_command(hand_id, cmd)

            # Camera overlay
            vis = bgr.copy()
            if kp2d is not None:
                vis = detector.draw_skeleton_on_image(vis, kp2d, style="default")
            status = "POWERLESS" if powerless else "ACTIVE"
            hand_status = "HAND:ON" if joint_pos is not None else "HAND:OFF"
            cv2.putText(vis, f"{status}  {hand_status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("xhand + sim retargeting", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                powerless = not powerless
                mode = 0 if powerless else 3
                for i in range(12):
                    cmd.finger_command[i].mode = mode
                device.send_command(hand_id, cmd)
                logger.info(f"Powerless: {powerless}")

            # Sapien render
            for _ in range(2):
                viewer.render()

    finally:
        logger.info("Shutting down xhand...")
        for i in range(12):
            cmd.finger_command[i].mode = 0
        device.send_command(hand_id, cmd)
        time.sleep(0.3)
        device.close_device()
        cv2.destroyAllWindows()
        logger.info("Done.")


# ── producer process ──────────────────────────────────────────────────────────

def produce_frame(queue: multiprocessing.Queue, camera_path: Optional[str] = None,
                  camera_model: Optional[str] = None,
                  camera_serial: Optional[str] = None):
    """Capture frames from RealSense (preferred) or OpenCV and push to queue.

    Camera selection when camera_path is None:
      - camera_serial given: open that exact device by serial number.
      - camera_model given (e.g. "D415"): open that exact model.
      - both None: prefer D435, fall back to D415.
    """
    if camera_path is None:
        try:
            import pyrealsense2 as rs

            ctx = rs.context()
            devices = list(ctx.query_devices())
            chosen = None
            if camera_serial is not None:
                for dev in devices:
                    if dev.get_info(rs.camera_info.serial_number) == camera_serial:
                        chosen = dev
                        break
                if chosen is None:
                    raise RuntimeError(f"No RealSense with serial {camera_serial!r} found")
            elif camera_model is not None:
                for dev in devices:
                    if camera_model.upper() in dev.get_info(rs.camera_info.name).upper():
                        chosen = dev
                        break
                if chosen is None:
                    raise RuntimeError(f"No RealSense {camera_model} found")
            else:
                for preferred in ("D435", "D415"):
                    for dev in devices:
                        if preferred in dev.get_info(rs.camera_info.name):
                            chosen = dev
                            break
                    if chosen is not None:
                        break
                if chosen is None:
                    raise RuntimeError("No RealSense D435 or D415 found")

            pipeline = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(chosen.get_info(rs.camera_info.serial_number))
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            pipeline.start(cfg)
            logger.info(f"RealSense opened: {chosen.get_info(rs.camera_info.name)}")

            while True:
                frames = pipeline.wait_for_frames()
                cf = frames.get_color_frame()
                if not cf:
                    continue
                queue.put(np.asarray(cf.get_data()))

        except Exception as e:
            logger.warning(f"RealSense error ({e}), falling back to OpenCV camera 0")
            _opencv_capture(queue, 0)
    else:
        idx = int(camera_path) if camera_path.isdigit() else camera_path
        _opencv_capture(queue, idx)


def _opencv_capture(queue: multiprocessing.Queue, idx):
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera: {idx}")
    while True:
        ok, frame = cap.read()
        if ok:
            queue.put(frame)
        time.sleep(1 / 30.0)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main(
    robot_name: RobotName = RobotName.xhand,
    retargeting_type: RetargetingType = RetargetingType.dexpilot,
    hand_type: HandType = HandType.right,
    camera_path: Optional[str] = None,
    camera_model: Optional[str] = None,
    camera_serial: Optional[str] = None,
    protocol: str = "EtherCAT",
    serial_port: str = "/dev/ttyUSB0",
    baud_rate: int = 3000000,
    kp: int = 100,
    kd: int = 0,
    tor_max: int = 300,
):
    """
    Run xhand hardware retargeting and sapien simulation side-by-side.

    Controls (camera window must be focused):
      p   toggle powerless mode
      q   quit
    """
    config_path = str(get_default_config_path(robot_name, retargeting_type, hand_type))
    robot_dir = str(Path(__file__).parent.parent.parent / "assets" / "robots" / "hands")

    queue: multiprocessing.Queue = multiprocessing.Queue(maxsize=4)

    producer = multiprocessing.Process(
        target=produce_frame, args=(queue, camera_path, camera_model, camera_serial),
        daemon=True,
    )
    consumer = multiprocessing.Process(
        target=run_retarget_and_control,
        args=(queue, config_path, robot_dir, protocol, serial_port, baud_rate, kp, kd, tor_max),
        daemon=True,
    )

    producer.start()
    consumer.start()

    try:
        consumer.join()
    except KeyboardInterrupt:
        logger.info("Interrupted")
    finally:
        producer.terminate()
        consumer.terminate()


if __name__ == "__main__":
    tyro.cli(main)
