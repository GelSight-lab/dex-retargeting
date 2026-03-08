# teleop/xhand_controller.py
"""Thin wrapper around xhand_control.XHandControl."""

import sys
import importlib.util
import numpy as np

# This file is named "xhand_controller.py" which shadows the installed PyPI
# package of the same name, causing a circular import when code here tries
# "from xhand_controller import xhand_control".
# Instead, load the compiled xhand_control extension directly by file path,
# bypassing the package name lookup entirely.
def _load_xhand_control():
    import glob as _glob
    for _sp in sys.path:
        if "site-packages" not in _sp and "dist-packages" not in _sp:
            continue
        _candidates = _glob.glob(
            f"{_sp}/xhand_controller/xhand_control*.so"
        )
        if _candidates:
            _spec = importlib.util.spec_from_file_location(
                "xhand_controller.xhand_control", _candidates[0]
            )
            _mod = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
            return _mod
    raise ImportError(
        "Cannot find xhand_control shared library in site-packages/xhand_controller/"
    )

xhand_control = _load_xhand_control()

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
        hand.close()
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
        """Set all 12 finger command modes and send."""
        for i in range(12):
            self._cmd.finger_command[i].mode = mode
        self._device.send_command(self._hand_id, self._cmd)

    def send(self, qpos: np.ndarray):
        """Send 12 joint positions (retargeting order → xhand order)."""
        qpos_xhand = qpos[_RETARGETING_TO_XHAND]
        for i in range(12):
            self._cmd.finger_command[i].position = float(qpos_xhand[i])
        self._device.send_command(self._hand_id, self._cmd)

    def close(self):
        """Set powerless and close device."""
        self.set_mode(0)
        self._device.close_device()

    def _open(self, protocol: str, serial_port: str, baud_rate: int):
        if protocol == "EtherCAT":
            devs = self._device.enumerate_devices("EtherCAT")
            if not devs:
                raise RuntimeError("No EtherCAT devices found")
            rsp = self._device.open_ethercat(devs[0])
        elif protocol == "RS485":
            rsp = self._device.open_serial(serial_port, baud_rate)
        else:
            raise ValueError(f"Unknown protocol: {protocol!r}")
        if rsp.error_code != 0:
            raise RuntimeError(f"Failed to open xhand: {rsp.error_message}")
        hands = self._device.list_hands_id()
        if hands:
            self._hand_id = hands[0]
        print(f"XHand opened, hand ID: {self._hand_id}")
