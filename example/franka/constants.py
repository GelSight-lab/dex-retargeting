import numpy as np

# Default home configuration (matches iamlab-cmu / Adelson lab panda setup)
_HOME_QPOS = np.array([0.0, -0.785398163, 0.0, -2.35619449, 0.0, 1.57079633, 0.785398163])

# Per-arm configs. robot_num matches the number passed to franka-interface
# (panda = 1/left, panda-1 = 2/right as in start_control_pc.sh).
FRANKA_ARM_CONFIG = {
    "left": {
        "robot_num": 1,
        "init_qpos": _HOME_QPOS.copy(),
        "gripper_control_speed": 0.1,
        "gripper_control_force": 20,
    },
    "right": {
        "robot_num": 2,
        "init_qpos": _HOME_QPOS.copy(),
        "gripper_control_speed": 0.1,
        "gripper_control_force": 20,
    },
}
