# teleop/wrist_tracker.py
"""Wrist position + rotation tracker → Franka arm Cartesian commands."""

import numpy as np
from typing import Optional


# ── Rotation helpers ─────────────────────────────────────────────────────────

def _R_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """3×3 rotation matrix → axis-angle vector (3,)."""
    angle = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-6:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2],
                     R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]]) / (2.0 * np.sin(angle))
    return angle * axis


def _axis_angle_to_R(aa: np.ndarray) -> np.ndarray:
    """Axis-angle vector (3,) → 3×3 rotation matrix (Rodrigues formula)."""
    angle = np.linalg.norm(aa)
    if angle < 1e-6:
        return np.eye(3)
    k = aa / angle
    K = np.array([[0, -k[2], k[1]],
                  [k[2], 0, -k[0]],
                  [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


# Camera-frame rotation axis → robot-base-frame rotation axis.
# Assumes camera mounted upright, facing the operator.
# Adjust _CAM_TO_ROBOT if camera is oriented differently.
_CAM_TO_ROBOT = np.array([
    [0,  0,  1],   # robot X ← camera Z (depth)
    [-1, 0,  0],   # robot Y ← -camera X
    [0, -1,  0],   # robot Z ← -camera Y
], dtype=np.float64)


# ── Tracker ──────────────────────────────────────────────────────────────────

class WristTracker:
    """
    Converts per-frame wrist observations into incremental Franka pose commands.

    Position input convention — wrist_3d: [x_pixels, y_pixels, z_meters]
    Camera→robot coordinate mapping (camera rotated 90° CCW around Z):
      robot_x = z_m          (depth → forward)
      robot_y = -x_m         (horizontal → lateral, flipped)
      robot_z = -y_m         (vertical → up/down, flipped)
    Pinhole approximation: fx = 600, cx = 320, cy = 240 (for 640×480).

    Rotation is tracked as frame-to-frame deltas (axis-angle) in camera frame,
    transformed to robot base frame via _CAM_TO_ROBOT. Off by default.

    Usage:
        tracker = WristTracker(franka, pos_scale=1.0, track_rotation=False)
        tracker.reset_reference()          # call after arm is at start pose
        # per frame:
        tracker.update(wrist_3d, wrist_rot)
        # on hand loss:
        tracker.reset()
        # keyboard toggle:
        tracker.motion_enabled = True
        tracker.toggle_rotation()
    """

    _FX: float = 600.0
    _CX: float = 320.0
    _CY: float = 240.0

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
        self.max_step = max_step          # max translation per step (m)
        self.track_rotation = track_rotation
        self.rot_scale = rot_scale
        self.rot_alpha = rot_alpha

        self.motion_enabled: bool = False

        self._last_wrist: Optional[np.ndarray] = None   # robot-frame wrist pos
        self._last_rot: Optional[np.ndarray] = None     # last hand rotation (3×3)
        self._last_pos_delta = np.zeros(3, dtype=np.float32)
        self._last_rot_delta = np.zeros(3, dtype=np.float32)  # EMA axis-angle
        self._target_pos: Optional[np.ndarray] = None
        self._target_rot: Optional[np.ndarray] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def reset_reference(self):
        """Snapshot current arm pose as the new tracking reference.

        Call this after the arm has moved to its starting position.
        Clears all tracking state so the next update() starts fresh.
        """
        from franka import FrankaPyArm
        state = self.franka.get_state()
        self._target_pos = np.array(state["arm_pos"], dtype=np.float32)
        self._target_rot = FrankaPyArm._quat_to_rotation_matrix(state["arm_quat"])
        self._last_wrist = None
        self._last_rot = None
        self._last_pos_delta[:] = 0.0
        self._last_rot_delta[:] = 0.0

    def reset(self):
        """Forget the last wrist position.

        Call when the hand disappears from view so there is no position jump
        when it reappears.
        """
        self._last_wrist = None
        self._last_rot = None
        self._last_pos_delta[:] = 0.0
        self._last_rot_delta[:] = 0.0

    def toggle_rotation(self):
        """Toggle rotation tracking on/off. Resets rotation state when turned off."""
        self.track_rotation = not self.track_rotation
        if not self.track_rotation:
            self._last_rot = None
            self._last_rot_delta[:] = 0.0
        state = "ON" if self.track_rotation else "OFF"
        print(f"[WristTracker] Rotation tracking {state}")

    def update(self, wrist_3d: np.ndarray, wrist_rot: Optional[np.ndarray] = None):
        """Process one frame of wrist observations and send a pose goal.

        Args:
            wrist_3d:  [x_px, y_px, z_m] wrist position from the camera.
            wrist_rot: (3×3) wrist rotation matrix in camera frame from MediaPipe.
                       Required only when track_rotation=True; ignored otherwise.
        """
        if self._target_pos is None:
            self.reset_reference()

        wrist_robot = self._project(wrist_3d)

        # On first detection: initialise reference and return without sending.
        if self._last_wrist is None:
            self._last_wrist = wrist_robot
            if self.track_rotation and wrist_rot is not None:
                self._last_rot = wrist_rot.copy()
            return

        # When motion is paused: keep reference current to avoid jumps on resume.
        if not self.motion_enabled:
            self._last_wrist = wrist_robot
            if self.track_rotation and wrist_rot is not None:
                self._last_rot = wrist_rot.copy()
            return

        # ── Position delta ────────────────────────────────────────────────────
        delta = (wrist_robot - self._last_wrist) * self.pos_scale
        self._last_wrist = wrist_robot

        norm = float(np.linalg.norm(delta))
        if norm > self.max_step:
            delta *= self.max_step / norm

        delta = self.pos_alpha * delta + (1.0 - self.pos_alpha) * self._last_pos_delta
        self._last_pos_delta = delta.copy()
        self._target_pos = self._target_pos + delta

        # ── Rotation delta ────────────────────────────────────────────────────
        if self.track_rotation and wrist_rot is not None:
            if self._last_rot is not None:
                d_rot = wrist_rot @ self._last_rot.T
                d_aa = _R_to_axis_angle(d_rot) * self.rot_scale
                d_aa = self.rot_alpha * d_aa + (1.0 - self.rot_alpha) * self._last_rot_delta
                self._last_rot_delta = d_aa.copy()
                d_aa_robot = _CAM_TO_ROBOT @ d_aa
                self._target_rot = _axis_angle_to_R(d_aa_robot) @ self._target_rot
            self._last_rot = wrist_rot.copy()

        # ── Send to arm ───────────────────────────────────────────────────────
        self.franka.send_pose_goal(
            {"translation": self._target_pos, "rotation": self._target_rot},
            use_speed_limit=False,
        )

    # ── Internal ──────────────────────────────────────────────────────────────

    def _project(self, wrist_3d: np.ndarray) -> np.ndarray:
        """Convert [x_px, y_px, z_m] to a robot-frame position vector."""
        z = max(float(wrist_3d[2]), 0.1)
        x_m = (float(wrist_3d[0]) - self._CX) * z / self._FX
        y_m = (float(wrist_3d[1]) - self._CY) * z / self._FX
        return np.array([z, -x_m, -y_m], dtype=np.float32)
