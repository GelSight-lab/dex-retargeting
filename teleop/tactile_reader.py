"""Background reader for the 3D-ViTac thumb tactile sensor.

Streams a 16x16 contact matrix over serial from the Arduino firmware in
`Tactile_Sensing_Firmware/`. On startup it collects a baseline (median over N
frames) for calibration, then exposes a thread-safe `is_in_contact()` flag that
goes True when any taxel exceeds `threshold` above baseline.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Optional

import cv2
import numpy as np
import serial
from loguru import logger


class ThumbTactileReader:
    """Threaded reader. After `start()`, `is_in_contact()` is a non-blocking bool."""

    ROW_LEN = 16
    NUM_ROWS = 16
    CALIB_FRAMES = 30
    HISTORY_LEN = 200  # rolling window of max-activation samples for the time-series plot

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baud: int = 2_000_000,
        threshold: float = 200.0,
    ):
        self.port = port
        self.baud = baud
        self.threshold = float(threshold)
        self._ser: Optional[serial.Serial] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._calibrated = threading.Event()
        self._recalibrate_request = threading.Event()
        self._baseline: Optional[np.ndarray] = None
        self._in_contact = False
        self._last_sum: float = 0.0  # sum of clipped activation across all 256 taxels
        self._last_activation: Optional[np.ndarray] = None  # 16x16, baseline-subtracted
        self._last_raw_frame: Optional[np.ndarray] = None   # latest raw 16x16 frame
        self._history: Deque[float] = deque(maxlen=self.HISTORY_LEN)

    # ── Public API ───────────────────────────────────────────────────────────

    def start(self):
        self._ser = serial.Serial(self.port, self.baud)
        self._ser.flush()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info(f"ThumbTactileReader: opened {self.port} @ {self.baud}, calibrating...")
        # Block briefly to ensure calibration finishes before retargeting starts.
        if not self._calibrated.wait(timeout=10.0):
            logger.warning("Tactile calibration did not finish in 10s; continuing anyway")
        else:
            logger.info("Tactile calibration complete")

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass

    def is_in_contact(self) -> bool:
        return self._in_contact

    def request_recalibration(self):
        """Ask the reader thread to recompute the baseline at the next iteration."""
        self._recalibrate_request.set()

    def nudge_baseline(self, alpha: float = 1.0):
        """Move the baseline toward the latest raw frame.
        alpha=1.0 → instant rebase (default), alpha=0.0 → no change.
        Intended to be called every frame while NOT in pinch so the activation
        signal stays normalized to ~0 in the absence of contact."""
        if self._baseline is None or self._last_raw_frame is None:
            return
        if alpha >= 1.0:
            self._baseline = self._last_raw_frame.copy()
        else:
            self._baseline = (1.0 - alpha) * self._baseline + alpha * self._last_raw_frame

    def last_sum_activation(self) -> float:
        """Sum of (clipped to >=0) activation across all 256 taxels in the latest frame."""
        return self._last_sum

    def last_activation(self) -> Optional[np.ndarray]:
        """Return the most recent 16x16 activation (baseline-subtracted), or None
        if no frame has been processed yet."""
        return self._last_activation

    def history(self) -> np.ndarray:
        """Return the rolling buffer of recent max-activation samples (oldest first)."""
        return np.asarray(self._history, dtype=np.float32)

    # ── Reader thread ────────────────────────────────────────────────────────

    def _read_frame(self) -> Optional[np.ndarray]:
        """Read one full 16x16 frame from serial. Returns None on parse failure."""
        rows = []
        while len(rows) < self.NUM_ROWS:
            if self._stop.is_set():
                return None
            if self._ser.in_waiting <= 0:
                time.sleep(0.0005)
                continue
            try:
                line = self._ser.readline().decode("utf-8", errors="ignore").strip()
            except Exception:
                continue
            if len(line) < 10:
                # Frame delimiter; abandon partial frame.
                rows = []
                continue
            try:
                vals = []
                for v in line.split():
                    v = v.replace("\x00", "").strip()
                    if v.lstrip("-").isdigit():
                        vals.append(int(v))
                if len(vals) == self.ROW_LEN:
                    rows.append(vals)
            except Exception:
                continue
        return np.asarray(rows, dtype=np.float32)

    def _calibrate(self) -> bool:
        """Collect CALIB_FRAMES frames and store the per-taxel median baseline.
        Returns True on success, False if calibration was aborted."""
        frames = []
        while len(frames) < self.CALIB_FRAMES and not self._stop.is_set():
            f = self._read_frame()
            if f is not None:
                frames.append(f)
        if not frames:
            return False
        self._baseline = np.median(np.stack(frames, axis=0), axis=0)
        return True

    def _loop(self):
        # Initial calibration.
        if not self._calibrate():
            logger.error("Tactile calibration failed: no frames received")
            self._calibrated.set()
            return
        self._calibrated.set()

        # Read loop.
        while not self._stop.is_set():
            if self._recalibrate_request.is_set():
                self._recalibrate_request.clear()
                self._calibrated.clear()
                logger.info("Recalibrating tactile baseline...")
                # Clear history so the plot doesn't show pre-recalibration values.
                self._history.clear()
                if self._calibrate():
                    self._calibrated.set()
                    logger.info("Recalibration complete.")
                else:
                    logger.warning("Recalibration aborted (no frames).")
                continue

            f = self._read_frame()
            if f is None:
                continue
            self._last_raw_frame = f
            activation = f - self._baseline
            sum_act = float(np.sum(np.clip(activation, 0.0, None)))
            self._last_sum = sum_act
            self._last_activation = activation
            self._history.append(sum_act)
            self._in_contact = sum_act > self.threshold


def render_tactile_heatmap(
    activation: np.ndarray,
    reading: float,
    in_contact: bool,
    history: Optional[np.ndarray] = None,
    threshold: Optional[float] = None,
    cell_px: int = 24,
    vmax_cell: float = 100.0,
    vmax_plot: Optional[float] = None,
    plot_height: int = 100,
) -> np.ndarray:
    """Render the 16x16 activation as a heatmap, with a rolling time-series strip below.

    Args:
        activation: 16x16 baseline-subtracted activation array.
        reading: scalar tactile reading to overlay (currently the sum across taxels).
        in_contact: whether the contact threshold is currently exceeded (changes border color).
        history: optional 1D array of recent reading samples (oldest first).
        threshold: optional contact threshold to overlay as a dashed horizontal line.
        cell_px: pixel size of each taxel cell.
        vmax_cell: per-taxel activation that maps to the brightest cell color.
        vmax_plot: y-axis cap for the time-series plot. Defaults to max(history)*1.2.
        plot_height: height in pixels of the time-series strip below the heatmap.
    """
    a = np.clip(activation, 0.0, vmax_cell) / max(vmax_cell, 1e-6)
    a8 = (a * 255).astype(np.uint8)
    big = cv2.resize(a8, (a8.shape[1] * cell_px, a8.shape[0] * cell_px),
                     interpolation=cv2.INTER_NEAREST)
    heatmap = cv2.applyColorMap(big, cv2.COLORMAP_JET)
    border = (0, 255, 0) if in_contact else (60, 60, 60)
    cv2.rectangle(heatmap, (0, 0), (heatmap.shape[1] - 1, heatmap.shape[0] - 1), border, 3)
    cv2.putText(
        heatmap, f"sum:{reading:.0f}  {'CONTACT' if in_contact else '----'}",
        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
    )

    if history is None or len(history) == 0:
        return heatmap

    W = heatmap.shape[1]
    plot = np.full((plot_height, W, 3), 30, dtype=np.uint8)

    # Auto-scale the y-axis if not provided.
    if vmax_plot is None:
        candidates = [float(np.max(history)) if len(history) else 0.0]
        if threshold is not None:
            candidates.append(float(threshold) * 1.2)
        vmax_plot = max(max(candidates), 1.0)

    # Threshold line (dashed, yellow).
    if threshold is not None:
        ty = int(plot_height - 1 - np.clip(threshold / vmax_plot, 0, 1) * (plot_height - 1))
        for x in range(0, W, 8):
            cv2.line(plot, (x, ty), (min(x + 4, W - 1), ty), (0, 200, 200), 1)

    # Top reference line (faint).
    cv2.line(plot, (0, 0), (W - 1, 0), (80, 80, 80), 1)

    # Time series: oldest left, newest right.
    n = len(history)
    xs = np.linspace(0, W - 1, n).astype(int)
    ys = (plot_height - 1
          - np.clip(history / vmax_plot, 0, 1) * (plot_height - 1)).astype(int)
    pts = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
    cv2.polylines(plot, [pts], isClosed=False, color=(0, 255, 0), thickness=2)

    cv2.putText(plot, f"{vmax_plot:.0f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    cv2.putText(plot, "0", (4, plot_height - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    if threshold is not None:
        cv2.putText(plot, f"thr:{threshold:.0f}", (W - 80, max(ty - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 200), 1)

    return np.vstack([heatmap, plot])
