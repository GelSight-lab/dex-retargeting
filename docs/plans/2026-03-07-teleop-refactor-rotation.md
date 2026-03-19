# Teleop Refactor + Rotation Tracking Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Refactor `teleop/teleop_xhand_franka.py` into modular components and add wrist rotation tracking to the Franka arm.

**Architecture:** Split the monolithic teleop script into four focused modules (`hand_tracker.py`, `xhand_controller.py`, `wrist_tracker.py`, `teleop_xhand_franka.py`). A background `HandTrackerThread` decouples camera capture from the control loop. `WristTracker` gains optional rotation tracking using the same delta + axis-angle + EMA approach as `show_franka_retargeting.py`.

**Tech Stack:** Python 3, OpenCV, MediaPipe (via `SingleHandDetector`), pyrealsense2, frankapy (`FrankaPyArm`), xhand_controller, numpy

---

## File map after refactor

```
teleop/
  hand_tracker.py          ← NEW: background thread for camera + MediaPipe
  xhand_controller.py      ← NEW: thin wrapper around xhand_control device
  wrist_tracker.py         ← NEW: position + rotation delta tracking
  teleop_xhand_franka.py   ← MODIFIED: slim orchestrator + CLI
```

---

### Task 1: Create `teleop/hand_tracker.py`

Extract all camera / MediaPipe logic into a background thread so the control loop is never blocked on frame capture.

**Files:**
- Create: `teleop/hand_tracker.py`

**Design:**

```python
# teleop/hand_tracker.py
"""Background thread: camera capture + MediaPipe hand detection."""

import threading
import time
from typing import Optional, Tuple
import cv2
import numpy as np

try:
    import pyrealsense2 as rs
    HAS_REALSENSE = True
except ImportError:
    HAS_REALSENSE = False


class HandTrackerThread(threading.Thread):
    """
    Runs camera capture + SingleHandDetector in a daemon thread.

    Consumers call get_latest() to get the most recent result without blocking.

    Result format:
        joint_pos  : (21, 3) float32 or None
        wrist_rot  : (3, 3) float32 or None  (MediaPipe wrist orientation)
        wrist_3d   : (3,)   float32 or None  — [x_px, y_px, z_m]
        img_bgr    : (H, W, 3) uint8 or None  (latest colour frame for display)
        timestamp  : float (monotonic)
    """

    def __init__(
        self,
        capture,                  # rs.pipeline or cv2.VideoCapture
        detector,                 # SingleHandDetector
        use_depth: bool = True,
        align=None,               # rs.align object (RealSense only)
    ):
        super().__init__(daemon=True)
        self.capture = capture
        self.detector = detector
        self.use_depth = use_depth
        self.align = align

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._joint_pos = None
        self._wrist_rot = None
        self._wrist_3d = None
        self._img_bgr = None
        self._keypoint_2d = None
        self._ts = None
        self.fps = 0.0
        self._fps_count = 0
        self._fps_t0 = time.monotonic()

    # ------------------------------------------------------------------
    def stop(self):
        self._stop.set()

    def get_latest(self) -> Tuple:
        """Thread-safe snapshot: (joint_pos, wrist_rot, wrist_3d, ts)."""
        with self._lock:
            return self._joint_pos, self._wrist_rot, self._wrist_3d, self._ts

    def get_latest_vis(self) -> Tuple:
        """Thread-safe snapshot for display: (img_bgr, keypoint_2d, ts)."""
        with self._lock:
            return self._img_bgr, self._keypoint_2d, self._ts

    def get_fps(self) -> float:
        with self._lock:
            return self.fps

    # ------------------------------------------------------------------
    def run(self):
        while not self._stop.is_set():
            try:
                bgr, depth_frame, img_w, img_h = self._read_frame()
                if bgr is None:
                    continue

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                _, joint_pos, kp2d, wrist_rot = self.detector.detect(rgb)

                wrist_3d = None
                if kp2d is not None:
                    wrist_3d = self._extract_wrist_3d(kp2d, depth_frame, img_w, img_h)

                now = time.monotonic()
                with self._lock:
                    self._joint_pos = joint_pos
                    self._wrist_rot = wrist_rot if joint_pos is not None else None
                    self._wrist_3d = wrist_3d
                    self._img_bgr = bgr
                    self._keypoint_2d = kp2d
                    self._ts = now
                    self._fps_count += 1
                    dt = now - self._fps_t0
                    if dt >= 1.0:
                        self.fps = self._fps_count / dt
                        self._fps_count = 0
                        self._fps_t0 = now
            except Exception as e:
                print(f"[HandTracker] {e}")

    def _read_frame(self):
        if HAS_REALSENSE and isinstance(self.capture, rs.pipeline):
            frames = self.capture.wait_for_frames()
            if self.use_depth and self.align is not None:
                frames = self.align.process(frames)
            cf = frames.get_color_frame()
            if not cf:
                return None, None, 640, 480
            bgr = np.asanyarray(cf.get_data())
            h, w = bgr.shape[:2]
            depth = frames.get_depth_frame() if self.use_depth else None
            return bgr, depth, w, h
        else:
            ok, bgr = self.capture.read()
            if not ok:
                return None, None, 640, 480
            h, w = bgr.shape[:2]
            return bgr, None, w, h

    def _extract_wrist_3d(self, kp2d, depth_frame, w, h) -> np.ndarray:
        """Return [x_px, y_px, z_m]. Falls back to z=0.5 if no depth."""
        lm = kp2d.landmark[0]
        u = int(np.clip(lm.x * w, 0, w - 1))
        v = int(np.clip(lm.y * h, 0, h - 1))
        z = 0.5  # default
        if depth_frame is not None:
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
            if depths:
                z = float(np.median(depths))
        return np.array([u, v, z], dtype=np.float32)
```

**Step 1: Write the file**
Copy the code above to `teleop/hand_tracker.py`.

**Step 2: Smoke-test import (no hardware needed)**
```bash
cd /home/yxma/src/vr-dex-retargeting/teleop
python -c "from hand_tracker import HandTrackerThread; print('OK')"
```
Expected: `OK`

**Step 3: Commit**
```bash
git add teleop/hand_tracker.py
git commit -m "feat(teleop): add HandTrackerThread for background camera capture"
```

---

### Task 2: Create `teleop/xhand_controller.py`

Wrap the raw `xhand_control` device into a clean class.

**Files:**
- Create: `teleop/xhand_controller.py`

**Design:**

```python
# teleop/xhand_controller.py
"""Thin wrapper around xhand_control.XHandControl."""

import numpy as np
from xhand_controller import xhand_control

# Retargeting output indices → xhand finger order
_RETARGETING_TO_XHAND = np.array([9, 10, 11, 0, 1, 2, 3, 4, 7, 8, 5, 6])


class XHandController:
    """
    Opens an XHand device and exposes simple send/mode control.

    Usage:
        hand = XHandController(protocol="EtherCAT")
        hand.set_mode(3)          # position control
        hand.send(qpos)           # 12-element array in retargeting order
        hand.set_mode(0)          # powerless
    """

    def __init__(
        self,
        protocol: str = "EtherCAT",
        serial_port: str = "/dev/ttyUSB0",
        baud_rate: int = 3000000,
        kp: int = 100,
        kd: int = 0,
        tor_max: int = 300,
    ):
        self._device = xhand_control.XHandControl()
        self._cmd = xhand_control.HandCommand_t()
        self._hand_id = 0

        for i in range(12):
            self._cmd.finger_command[i].id = i
            self._cmd.finger_command[i].kp = kp
            self._cmd.finger_command[i].ki = 0
            self._cmd.finger_command[i].kd = kd
            self._cmd.finger_command[i].position = 0.0
            self._cmd.finger_command[i].tor_max = tor_max
            self._cmd.finger_command[i].mode = 3

        self._open(protocol, serial_port, baud_rate)

    def set_mode(self, mode: int):
        for i in range(12):
            self._cmd.finger_command[i].mode = mode
        self._device.send_command(self._hand_id, self._cmd)

    def send(self, qpos: np.ndarray):
        """Send 12 joint positions (retargeting order)."""
        qpos_xhand = qpos[_RETARGETING_TO_XHAND]
        for i in range(12):
            self._cmd.finger_command[i].position = float(qpos_xhand[i])
        self._device.send_command(self._hand_id, self._cmd)

    def close(self):
        self.set_mode(0)
        self._device.close_device()

    def _open(self, protocol, serial_port, baud_rate):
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
        print(f"XHand opened, hand ID: {self._hand_id}")
```

**Step 1: Write the file**
Copy code above to `teleop/xhand_controller.py`.

**Step 2: Smoke-test import**
```bash
python -c "from xhand_controller import XHandController; print('OK')"
```
Expected: `OK`

**Step 3: Commit**
```bash
git add teleop/xhand_controller.py
git commit -m "feat(teleop): extract XHandController wrapper class"
```

---

### Task 3: Create `teleop/wrist_tracker.py` with rotation tracking

This is the core new feature. Tracks both position delta and rotation delta from the MediaPipe wrist orientation, using the same approach as `show_franka_retargeting.py`.

**Files:**
- Create: `teleop/wrist_tracker.py`

**Rotation tracking approach:**

```
wrist_rot (3×3, camera frame, from MediaPipe)
  │
  ├─ delta_rot = wrist_rot @ last_rot.T        (relative rotation this frame)
  ├─ delta_aa  = R_to_axis_angle(delta_rot)    (axis-angle representation)
  ├─ delta_aa *= rot_scale                      (scale sensitivity)
  ├─ delta_aa  = rot_alpha*delta_aa + (1-rot_alpha)*last_delta_aa  (EMA)
  ├─ delta_aa_robot = CAM_TO_ROBOT @ delta_aa  (transform axis to robot frame)
  └─ target_rot = axis_angle_to_R(delta_aa_robot) @ current_rot
```

Camera-to-robot axis transform (camera mounted upright, facing operator):
```python
CAM_TO_ROBOT = np.array([
    [0,  0,  1],   # robot X ← camera Z (depth)
    [-1, 0,  0],   # robot Y ← -camera X
    [0, -1,  0],   # robot Z ← -camera Y
])
```

**Design:**

```python
# teleop/wrist_tracker.py
"""Wrist position + rotation tracker → Franka arm Cartesian commands."""

import numpy as np
from typing import Optional

# Lazy import to avoid hard dep at module load
_FrankaPyArm = None


def _get_franka_cls():
    global _FrankaPyArm
    if _FrankaPyArm is None:
        from franka import FrankaPyArm
        _FrankaPyArm = FrankaPyArm
    return _FrankaPyArm


# ── Rotation helpers ────────────────────────────────────────────────────────

def _R_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """3×3 rotation matrix → axis-angle (3,)."""
    angle = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-6:
        return np.zeros(3)
    axis = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]) / (2.0 * np.sin(angle))
    return angle * axis


def _axis_angle_to_R(aa: np.ndarray) -> np.ndarray:
    """Axis-angle (3,) → 3×3 rotation matrix (Rodrigues)."""
    angle = np.linalg.norm(aa)
    if angle < 1e-6:
        return np.eye(3)
    k = aa / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


# Camera-frame rotation axis → robot-base-frame rotation axis
# Assumes camera mounted upright facing the operator.
# Adjust if camera orientation is different.
_CAM_TO_ROBOT = np.array([
    [0,  0,  1],
    [-1, 0,  0],
    [0, -1,  0],
], dtype=np.float32)

# ── Tracker ─────────────────────────────────────────────────────────────────

class WristTracker:
    """
    Converts per-frame [x_px, y_px, z_m] + (3×3) wrist rotation into
    incremental Franka Cartesian pose commands.

    Position convention (camera rotated 90° CCW around Z):
      robot_x = z_m          (depth → forward)
      robot_y = -x_m         (horizontal → lateral, flipped)
      robot_z = -y_m         (vertical → up/down, flipped)

    Rotation is tracked as frame-to-frame deltas in camera frame,
    then transformed to the robot base frame via _CAM_TO_ROBOT.

    Pinhole approximation: fx = 600, cx = 320, cy = 240 (640×480).
    """

    _FX, _CX, _CY = 600.0, 320.0, 240.0

    def __init__(
        self,
        franka,
        pos_scale: float = 1.0,
        pos_alpha: float = 0.3,
        max_step: float = 0.03,
        track_rotation: bool = False,
        rot_scale: float = 1.0,
        rot_alpha: float = 0.3,
    ):
        self.franka = franka
        self.pos_scale = pos_scale
        self.pos_alpha = pos_alpha
        self.max_step = max_step
        self.track_rotation = track_rotation
        self.rot_scale = rot_scale
        self.rot_alpha = rot_alpha

        self.motion_enabled: bool = False

        self._last_wrist: Optional[np.ndarray] = None   # robot-frame wrist pos
        self._last_rot: Optional[np.ndarray] = None     # last hand rotation (3×3)
        self._last_pos_delta = np.zeros(3, dtype=np.float32)
        self._last_rot_delta = np.zeros(3, dtype=np.float32)  # axis-angle
        self._target_pos: Optional[np.ndarray] = None
        self._target_rot: Optional[np.ndarray] = None

    def reset_reference(self):
        """Snapshot current arm pose as the new tracking reference."""
        FrankaPyArm = _get_franka_cls()
        state = self.franka.get_state()
        self._target_pos = np.array(state["arm_pos"], dtype=np.float32)
        self._target_rot = FrankaPyArm._quat_to_rotation_matrix(state["arm_quat"])
        self._last_wrist = None
        self._last_rot = None
        self._last_pos_delta[:] = 0
        self._last_rot_delta[:] = 0

    def reset(self):
        """Forget last wrist (call when hand disappears to avoid jump)."""
        self._last_wrist = None
        self._last_rot = None
        self._last_pos_delta[:] = 0
        self._last_rot_delta[:] = 0

    def toggle_rotation(self):
        self.track_rotation = not self.track_rotation
        if not self.track_rotation:
            self._last_rot = None
            self._last_rot_delta[:] = 0
        state = "ON" if self.track_rotation else "OFF"
        print(f"[WristTracker] Rotation tracking {state}")

    def update(self, wrist_3d: np.ndarray, wrist_rot: Optional[np.ndarray] = None):
        """
        Call once per frame when hand is detected.

        Args:
            wrist_3d:  [x_px, y_px, z_m]
            wrist_rot: (3×3) wrist rotation from MediaPipe (camera frame).
                       Required when track_rotation=True.
        """
        if self._target_pos is None:
            self.reset_reference()

        wrist_robot = self._project(wrist_3d)

        if self._last_wrist is None:
            self._last_wrist = wrist_robot
            if self.track_rotation and wrist_rot is not None:
                self._last_rot = wrist_rot.copy()
            return

        if not self.motion_enabled:
            self._last_wrist = wrist_robot
            if self.track_rotation and wrist_rot is not None:
                self._last_rot = wrist_rot.copy()
            return

        # ── Position delta ──────────────────────────────────────────────
        delta = (wrist_robot - self._last_wrist) * self.pos_scale
        self._last_wrist = wrist_robot

        norm = float(np.linalg.norm(delta))
        if norm > self.max_step:
            delta *= self.max_step / norm

        delta = self.pos_alpha * delta + (1.0 - self.pos_alpha) * self._last_pos_delta
        self._last_pos_delta = delta
        self._target_pos = self._target_pos + delta

        # ── Rotation delta ──────────────────────────────────────────────
        if self.track_rotation and wrist_rot is not None:
            if self._last_rot is not None:
                d_rot = wrist_rot @ self._last_rot.T
                d_aa = _R_to_axis_angle(d_rot) * self.rot_scale
                d_aa = self.rot_alpha * d_aa + (1.0 - self.rot_alpha) * self._last_rot_delta
                self._last_rot_delta = d_aa
                d_aa_robot = _CAM_TO_ROBOT @ d_aa
                self._target_rot = _axis_angle_to_R(d_aa_robot) @ self._target_rot
            self._last_rot = wrist_rot.copy()

        # ── Send ────────────────────────────────────────────────────────
        self.franka.send_pose_goal(
            {"translation": self._target_pos, "rotation": self._target_rot},
            use_speed_limit=False,
        )

    def _project(self, wrist_3d: np.ndarray) -> np.ndarray:
        """[x_px, y_px, z_m] → robot-frame vector."""
        z = max(float(wrist_3d[2]), 0.1)
        x_m = (float(wrist_3d[0]) - self._CX) * z / self._FX
        y_m = (float(wrist_3d[1]) - self._CY) * z / self._FX
        return np.array([z, -x_m, -y_m], dtype=np.float32)
```

**Step 1: Write the file**
Copy code above to `teleop/wrist_tracker.py`.

**Step 2: Unit-test rotation helpers (no hardware needed)**
```bash
cd /home/yxma/src/vr-dex-retargeting/teleop
python - <<'EOF'
import numpy as np
from wrist_tracker import _R_to_axis_angle, _axis_angle_to_R

# Round-trip: random rotation -> axis-angle -> rotation
aa = np.array([0.1, 0.2, 0.3])
R = _axis_angle_to_R(aa)
aa2 = _R_to_axis_angle(R)
assert np.allclose(aa, aa2, atol=1e-6), f"Round-trip failed: {aa} vs {aa2}"

# Zero rotation
R_eye = _axis_angle_to_R(np.zeros(3))
assert np.allclose(R_eye, np.eye(3)), "Identity failed"

print("Rotation helpers OK")
EOF
```
Expected: `Rotation helpers OK`

**Step 3: Smoke-test WristTracker import**
```bash
python -c "from wrist_tracker import WristTracker; print('OK')"
```
Expected: `OK`

**Step 4: Commit**
```bash
git add teleop/wrist_tracker.py
git commit -m "feat(teleop): add WristTracker with position + rotation delta tracking"
```

---

### Task 4: Refactor `teleop/teleop_xhand_franka.py`

Replace the current monolith with a slim orchestrator that uses the three new modules.

**Files:**
- Modify: `teleop/teleop_xhand_franka.py` (full rewrite)

**Design of the new main file:**

```python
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
from xhand_controller import XHandController   # local module in teleop/
from wrist_tracker import WristTracker         # local module in teleop/


def _open_realsense(fps: int = 30):
    """Open RealSense colour + depth. Returns (pipeline, align) or raises."""
    import pyrealsense2 as rs
    ctx = rs.context()
    if not ctx.query_devices():
        raise RuntimeError("No RealSense devices found")
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, fps)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
    pipeline.start(cfg)
    align = rs.align(rs.stream.color)
    return pipeline, align


class XHandFrankaTeleop:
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
        use_display: bool = True,
    ):
        hand_type = "Right" if "right" in config_path.lower() else "Left"

        # Retargeting
        RetargetingConfig.set_default_urdf_dir(robot_dir)
        self.retargeting = RetargetingConfig.load_from_file(config_path).build()

        # Hand detector
        detector = SingleHandDetector(hand_type=hand_type, selfie=False)

        # Camera + background tracker thread
        capture, align = self._open_camera(camera_path)
        self.tracker = HandTrackerThread(capture, detector,
                                         use_depth=(align is not None), align=align)
        self._capture = capture   # kept for cleanup

        # XHand
        self.xhand = XHandController(protocol=protocol, serial_port=serial_port,
                                     baud_rate=baud_rate, kp=kp, kd=kd, tor_max=tor_max)

        # Franka
        cfg = FRANKA_ARM_CONFIG[franka_side]
        self.franka = FrankaPyArm(config=cfg, side=franka_side, use_gripper=False)
        self.wrist_tracker = WristTracker(
            self.franka,
            pos_scale=pos_scale,
            track_rotation=track_rotation,
            rot_scale=rot_scale,
        )

        self.use_display = use_display

    def _open_camera(self, camera_path):
        if camera_path is None:
            try:
                pipeline, align = _open_realsense()
                logger.info("RealSense opened (colour + depth)")
                return pipeline, align
            except Exception as e:
                logger.warning(f"RealSense failed ({e}), falling back to OpenCV")
        idx = int(camera_path) if (camera_path and camera_path.isdigit()) else (camera_path or 0)
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera: {camera_path}")
        logger.info(f"OpenCV camera opened: {idx}")
        return cap, None   # no align → no depth

    def run(self):
        print("\n" + "=" * 60)
        print("XHand + Franka Teleop")
        print("  Space  toggle Franka motion on/off")
        print("  r      reset Franka reference")
        print("  t      toggle rotation tracking")
        print("  p      toggle xhand powerless")
        print("  q      quit")
        print("=" * 60 + "\n")

        # Arm: home → start impedance → move to start pose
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
        self.franka.send_pose_goal({"translation": start_pos, "rotation": start_rot},
                                   use_speed_limit=True)
        time.sleep(2.0)
        self.wrist_tracker.reset_reference()
        logger.info(f"Arm ready at {self.wrist_tracker._target_pos}")

        # Start background camera thread
        self.tracker.start()

        last_qpos = np.zeros(12)
        powerless = False
        fps_timer = time.time()
        frame_count = 0
        max_result_age = 0.5   # seconds

        try:
            while True:
                joint_pos, wrist_rot, wrist_3d, ts = self.tracker.get_latest()
                hand_detected = (
                    ts is not None
                    and (time.monotonic() - ts) <= max_result_age
                    and joint_pos is not None
                    and wrist_3d is not None
                )

                if hand_detected:
                    # XHand retargeting
                    indices = self.retargeting.optimizer.target_link_human_indices
                    ret_type = self.retargeting.optimizer.retargeting_type
                    ref = (joint_pos[indices, :] if ret_type == "POSITION"
                           else joint_pos[indices[1]] - joint_pos[indices[0]])
                    last_qpos = self.retargeting.retarget(ref)
                    if not powerless:
                        self.xhand.send(last_qpos)

                    # Franka wrist
                    self.wrist_tracker.update(wrist_3d, wrist_rot)
                else:
                    if not powerless:
                        self.xhand.send(last_qpos)   # keep-alive
                    self.wrist_tracker.reset()

                # Display
                if self.use_display:
                    img, kp2d, _ = self.tracker.get_latest_vis()
                    if img is not None:
                        vis = img.copy()
                        # ... overlay (see Task 5 for exact overlay code)
                        self._draw_overlay(vis, kp2d, powerless, frame_count, fps_timer)
                        cv2.imshow("XHand + Franka Teleop", vis)
                        frame_count += 1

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

        except KeyboardInterrupt:
            logger.info("Interrupted")
        finally:
            self._cleanup()

    def _draw_overlay(self, vis, kp2d, powerless, frame_count, fps_timer):
        from single_hand_detector import SingleHandDetector as D
        if kp2d is not None:
            vis[:] = self.tracker.detector.draw_skeleton_on_image(vis, kp2d, style="default")

        motion = "ON" if self.wrist_tracker.motion_enabled else "PAUSED"
        rot = "ROT:ON" if self.wrist_tracker.track_rotation else "ROT:OFF"
        hand = "XHAND:OFF" if powerless else "XHAND:ON"
        fps = frame_count / max(time.time() - fps_timer, 1e-3)
        text = f"Franka:{motion}  {rot}  {hand}  FPS:{fps:.0f}"
        cv2.putText(vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

    def _cleanup(self):
        logger.info("Cleaning up...")
        self.tracker.stop()
        self.xhand.close()
        self.franka.stop_impedance_control()
        self.franka.close()
        import pyrealsense2 as rs
        if isinstance(self._capture, rs.pipeline):
            self._capture.stop()
        else:
            self._capture.release()
        cv2.destroyAllWindows()
        logger.info("Done.")


def main(
    robot_name: RobotName = RobotName.xhand,
    retargeting_type: RetargetingType = RetargetingType.dexpilot,
    hand_type: HandType = HandType.right,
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
    no_display: bool = False,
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
        use_display=not no_display,
    ).run()


if __name__ == "__main__":
    tyro.cli(main)
```

**Step 1: Replace `teleop/teleop_xhand_franka.py` with the new version**

**Step 2: Smoke-test import (no hardware)**
```bash
cd /home/yxma/src/vr-dex-retargeting/teleop
python -c "
import sys
from pathlib import Path
sys.path.append(str(Path('..') / 'example' / 'vector_retargeting'))
sys.path.append(str(Path('..') / 'example' / 'xhand'))
sys.path.append(str(Path('..') / 'example'))
from wrist_tracker import WristTracker
from hand_tracker import HandTrackerThread
print('imports OK')
"
```
Expected: `imports OK`

**Step 3: Verify CLI help works**
```bash
python teleop_xhand_franka.py --help
```
Expected: tyro usage printed, includes `--track-rotation`, `--rot-scale`, `--franka-side`

**Step 4: Commit**
```bash
git add teleop/teleop_xhand_franka.py
git commit -m "feat(teleop): modular refactor + rotation tracking + background HandTrackerThread"
```

---

### Task 5: Manual hardware verification

Run with rotation tracking **disabled** first to confirm position control still works:

```bash
cd /home/yxma/src/vr-dex-retargeting/teleop
python teleop_xhand_franka.py \
    --franka-side right \
    --hand-type right \
    --retargeting-type dexpilot \
    --pos-scale 1.0
```

1. Arm homes and moves to start pose ✓
2. Press **Space** — Franka starts following wrist ✓
3. Move hand left/right/up/down — arm follows ✓
4. Press **p** — XHand goes powerless ✓
5. Press **q** — clean shutdown ✓

Then test rotation tracking:

```bash
python teleop_xhand_franka.py \
    --franka-side right \
    --hand-type right \
    --track-rotation \
    --rot-scale 0.5
```

1. Press **Space**, then rotate wrist — arm end-effector rotates ✓
2. Press **t** — rotation tracking toggles off, arm holds orientation ✓
3. Press **r** — reference resets, no jump ✓

**Tuning rotation:**
- If rotation is too aggressive: lower `--rot-scale` (try 0.3)
- If rotation lags/overshoots: adjust `rot_alpha` in `WristTracker.__init__` (lower = more smoothing)
- If rotation axis feels wrong: modify `_CAM_TO_ROBOT` matrix in `wrist_tracker.py`

---

## Summary of key design decisions

| Decision | Rationale |
|---|---|
| `HandTrackerThread` as background thread | Decouples camera (~30 Hz) from control loop; control loop polls latest result |
| Rotation off by default | Safe default; toggled with `t` at runtime |
| Rotation held fixed (not tracked) when `track_rotation=False` | Same behaviour as before refactor |
| `max_result_age=0.5s` staleness check | Prevents using stale detections after hand leaves frame |
| Rotation uses axis-angle + EMA smoothing | Matches `show_franka_retargeting.py`; numerically stable |
| `_CAM_TO_ROBOT` is a constant in `wrist_tracker.py` | Easy to find and adjust for different camera mounting |
