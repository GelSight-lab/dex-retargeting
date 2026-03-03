#!/usr/bin/env python3
"""
Direct xhand control script for sending commands to the xhand device.
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../xhand'))

from xhand_controller import xhand_control
import time
import numpy as np


class XHandDirectControl:
    def __init__(self, hand_id=0, protocol='EtherCAT', serial_port='/dev/ttyUSB0', baud_rate=3000000):
        """
        Initialize xhand direct control.

        Args:
            hand_id: Hand ID (default 0)
            protocol: Communication protocol ('EtherCAT' or 'RS485')
            serial_port: Serial port for RS485 (default '/dev/ttyUSB0')
            baud_rate: Baud rate for RS485 (default 3000000)
        """
        self._hand_id = hand_id
        self._device = xhand_control.XHandControl()
        self._hand_command = xhand_control.HandCommand_t()

        # Initialize hand command with default values
        for i in range(12):
            self._hand_command.finger_command[i].id = i
            self._hand_command.finger_command[i].kp = 100
            self._hand_command.finger_command[i].ki = 0
            self._hand_command.finger_command[i].kd = 0
            self._hand_command.finger_command[i].position = 0.1
            self._hand_command.finger_command[i].tor_max = 300
            self._hand_command.finger_command[i].mode = 3  # Position mode

        # Open device
        self._open_device(protocol, serial_port, baud_rate)

    def _open_device(self, protocol, serial_port, baud_rate):
        """Open the xhand device."""
        print(f"Opening xhand device with {protocol}...")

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

        print(f"✓ Device opened successfully")

        # List hand IDs
        hands = self._device.list_hands_id()
        if hands:
            self._hand_id = hands[0]
            print(f"✓ Found hand ID: {self._hand_id}")

    def set_finger_positions(self, positions, kp=100, kd=0, tor_max=300, mode=3):
        """
        Set finger positions directly.

        Args:
            positions: List/array of 12 finger positions in radians or degrees
            kp: Position gain (default 100)
            kd: Derivative gain (default 0)
            tor_max: Maximum torque (default 300)
            mode: Control mode (0: powerless, 3: position, 5: powerful)
        """
        if len(positions) != 12:
            raise ValueError("Must provide 12 finger positions")

        for i in range(12):
            self._hand_command.finger_command[i].id = i
            self._hand_command.finger_command[i].kp = kp
            self._hand_command.finger_command[i].ki = 0
            self._hand_command.finger_command[i].kd = kd
            self._hand_command.finger_command[i].position = positions[i]
            self._hand_command.finger_command[i].tor_max = tor_max
            self._hand_command.finger_command[i].mode = mode

        error_struct = self._device.send_command(self._hand_id, self._hand_command)
        if error_struct.error_code != 0:
            print(f"Warning: send_command error - {error_struct.error_message}")

        return error_struct.error_code == 0

    def set_hand_mode(self, mode):
        """
        Set hand control mode.

        Args:
            mode: 0 (powerless), 3 (position), 5 (powerful)
        """
        for i in range(12):
            self._hand_command.finger_command[i].mode = mode

        error_struct = self._device.send_command(self._hand_id, self._hand_command)
        print(f"Set hand mode to {mode}: {error_struct.error_code == 0}")
        return error_struct.error_code == 0

    def read_state(self, force_update=True):
        """
        Read current hand state.

        Args:
            force_update: Force update state (default True)

        Returns:
            Hand state object or None if error
        """
        error_struct, state = self._device.read_state(self._hand_id, force_update)
        if error_struct.error_code != 0:
            print(f"Error reading state: {error_struct.error_message}")
            return None
        return state

    def get_finger_positions(self):
        """
        Get current finger positions.

        Returns:
            Array of 12 finger positions in radians, or None if error
        """
        state = self.read_state()
        if state is None:
            return None

        positions = np.zeros(12)
        for i in range(12):
            positions[i] = state.finger_state[i].position

        return positions

    def close(self):
        """Close the device."""
        print("Closing xhand device...")
        self._device.close_device()


def main():
    """Example usage of direct xhand control."""
    import argparse

    parser = argparse.ArgumentParser(description='Direct xhand control')
    parser.add_argument('--protocol', type=str, default='EtherCAT',
                       choices=['EtherCAT', 'RS485'],
                       help='Communication protocol')
    parser.add_argument('--serial-port', type=str, default='/dev/ttyUSB0',
                       help='Serial port for RS485')
    parser.add_argument('--baud-rate', type=int, default=3000000,
                       help='Baud rate for RS485')
    parser.add_argument('--hand-id', type=int, default=0,
                       help='Hand ID')

    args = parser.parse_args()

    # Initialize controller
    controller = XHandDirectControl(
        hand_id=args.hand_id,
        protocol=args.protocol,
        serial_port=args.serial_port,
        baud_rate=args.baud_rate
    )

    try:
        # Set to powerless mode first
        print("\nSetting hand to powerless mode...")
        controller.set_hand_mode(mode=0)
        time.sleep(1)

        # Set to position control mode
        print("\nSetting hand to position control mode...")
        controller.set_hand_mode(mode=3)
        time.sleep(1)

        # Example: Send some preset positions
        print("\nSending preset hand positions...")

        # Open palm (all fingers extended)
        open_palm = np.deg2rad([0, 80.66, 33.2, 0.00, 5.11, 0, 6.53, 0, 6.76, 4.41, 10.13, 0])
        print("  → Open palm")
        controller.set_finger_positions(open_palm)
        time.sleep(2)

        # Closed fist
        fist = np.deg2rad([11.85, 74.58, 40, -3.08, 106.02, 110, 109.75, 107.56, 107.66, 110, 109.1, 109.15])
        print("  → Closed fist")
        controller.set_finger_positions(fist)
        time.sleep(2)

        # Back to open
        print("  → Back to open palm")
        controller.set_finger_positions(open_palm)
        time.sleep(1)

        # Read current state
        print("\nReading hand state...")
        positions = controller.get_finger_positions()
        if positions is not None:
            print(f"Current positions (deg): {np.rad2deg(positions)}")

        # Set to powerless mode before exit
        print("\nSetting hand to powerless mode before exit...")
        controller.set_hand_mode(mode=0)

    finally:
        controller.close()
        print("Done!")


if __name__ == "__main__":
    main()
