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
