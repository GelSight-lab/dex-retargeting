# XHand + Franka Arm Teleop

Real-time teleoperation of the XHand dexterous hand (finger retargeting) and a Franka Panda arm (wrist Cartesian control) from a single RealSense camera using MediaPipe hand detection.

## Overview

```
Camera (RealSense D435)
    │
    ├─ MediaPipe hand landmarks
    │       ├─ Finger joint positions  →  dex-retargeting  →  XHand (EtherCAT)
    │       └─ Wrist pose delta        →  WristTracker     →  Franka arm (frankapy)
```

## Prerequisites

- [frankapy](https://github.com/iamlab-cmu/frankapy) and [franka-interface](https://github.com/iamlab-cmu/franka-interface) compiled and installed
- XHand SDK (EtherCAT or RS485)
- RealSense D435 camera
- ROS Noetic

---

## Step 1 — Source ROS and FrankaPy

Open every terminal used for Franka control with:

```bash
source /opt/ros/noetic/setup.bash
source ~/frankapy/catkin_ws/devel/setup.bash --extend
```

---

## Step 2 — Unlock the arm and enable FCI

Navigate to the Franka Desk web interface and enable FCI:

| Arm   | IP            | Desk URL                    |
|-------|---------------|-----------------------------|
| Left  | 172.16.0.2    | https://172.16.0.2/desk/    |
| Right | 172.16.0.3    | https://172.16.0.3/desk/    |

Unlock the robot and confirm FCI is active before proceeding.

---

## Step 3 — Start the franka-interface control PC bridge

**Terminal A** (keep running):

```bash
conda activate panda
cd ~/frankapy

# Left arm (robot 1, gelsight-panda), YARG gripper → -g 0
./bash_scripts/start_control_pc.sh -u gelsight -i gelsight-panda -d src/franka-interface -g 0

# Right arm (robot 2, gelsight-panda-1), Franka gripper → -g 1
./bash_scripts/start_control_pc.sh -u gelsight -i gelsight-panda-1 -r 2 -d src/franka-interface -g 1
```

Use `-g 0` for YARG gripper, `-g 1` for standard Franka gripper.
Keep this terminal open — it maintains the real-time communication link.

---

## Step 4 — Start the XHand daemon

**Terminal B** (keep running):

```bash
sudo pkill -9 hand_main          # clear any stale process
sudo /usr/local/redis7.4/bin/redis-cli shutdown 2>/dev/null

sudo sysctl vm.overcommit_memory=1
sudo sysctl -w net.core.somaxconn=1024

sudo /usr/local/redis7.4/bin/redis-server --daemonize yes
sudo /usr/local/apache-iotdb-1.3.0-all-bin/sbin/start-standalone.sh
sleep 3

sudo /usr/local/xhand/hand_main
```

Or use the provided helper script:

```bash
bash ../example/xhand/start_xhand_manual.sh
```

---

## Step 5 — Run the teleop script

**Terminal C**:

```bash
conda activate <your-env>
cd /home/yxma/src/vr-dex-retargeting/teleop

python teleop_xhand_franka.py \
    --franka-side right \
    --hand-type right \
    --retargeting-type dexpilot \
    --pos-scale 1.0
```

The script will:
1. Connect to the Franka arm and move it to home position
2. Start Cartesian impedance control
3. Open the RealSense camera (colour + depth)
4. Begin the retargeting loop

### Common options

| Flag | Default | Description |
|------|---------|-------------|
| `--franka-side` | `right` | Which arm (`left` / `right`) |
| `--hand-type` | `right` | Which hand to track |
| `--retargeting-type` | `dexpilot` | Retargeting algorithm |
| `--pos-scale` | `1.0` | Scale wrist position deltas (increase for larger movements) |
| `--protocol` | `EtherCAT` | XHand connection (`EtherCAT` / `RS485`) |
| `--no-display` | off | Disable the OpenCV preview window |

### Keyboard shortcuts (OpenCV window)

| Key | Action |
|-----|--------|
| `q` | Quit and clean up |
| `p` | Toggle XHand powerless mode (safe to reposition fingers) |

---

## Calibration (optional but recommended)

By default wrist control uses **delta/incremental** Cartesian control with no calibration — the arm follows relative changes in hand position and orientation.

For **absolute** Cartesian mapping, pass a `cam_to_robot_R` 3×3 rotation matrix
that maps camera-frame vectors to robot-base-frame vectors. Obtain this from a
standard hand-eye calibration (e.g. move the arm to known poses while detecting
an ArUco marker visible to the RealSense).

---

## Troubleshooting

**`FrankaArmCommException: FrankaInterface status not ready`**
→ The control PC bridge (Step 3) is not running, or ROS is not sourced.

**`RuntimeError: No EtherCAT devices found`**
→ XHand daemon (Step 4) is not running, or EtherCAT interface is not enabled.

**`RuntimeError: No RealSense devices found`**
→ Camera not plugged in or in use by another process (`sudo pkill realsense-viewer`).

**Arm moves erratically / too fast**
→ Lower `--pos-scale` (try `0.3`–`0.5`).

**FCI error after idle**
→ Re-enable FCI in the Desk web interface and restart Step 3.
