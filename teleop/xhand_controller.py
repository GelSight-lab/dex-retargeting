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
