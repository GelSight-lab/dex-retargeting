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
Note: ROS and frankapy are typically pre-sourced in the bash environment. If you encounter connection issues, run the following commands to source ros and frankapy correctly. 
```bash
source /opt/ros/noetic/setup.bash
source ~/frankapy/catkin_ws/devel/setup.bash --extend
```

If using a new Python environment, install frankapy with `pip install -e .` in the frankapy dir. 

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

# Left arm (robot 1, gelsight-panda), xhand → -g 0
./bash_scripts/start_control_pc.sh -u gelsight -i gelsight-panda -d src/franka-interface -g 0

# Right arm (robot 2, gelsight-panda-1), Franka gripper → -g 1
./bash_scripts/start_control_pc.sh -u gelsight -i gelsight-panda-1 -r 2 -d src/franka-interface -g 1
```

Use `-g 0` for customized gripper, `-g 1` for standard Franka gripper.
Keep this terminal open — it maintains the real-time communication link.

---

## Step 4 — Run the teleop script

**Terminal B**:

```bash
conda activate <your-env>
cd /home/yxma/src/vr-dex-retargeting/teleop

python teleop_xhand_franka.py \
    --franka-side left \
    --hand-type right \
    --retargeting-type dexpilot \
    --pos-scale 1.0
```

The script will:
1. Connect to the Franka arm and move it to home position
2. Start Cartesian impedance control
3. Open the RealSense camera (colour + depth)
4. Begin the retargeting loop


## Step X — Start the XHand daemon for testing and debugging

**Terminal** (keep running):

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
bash ./example/xhand/start_xhand_manual.sh
```

---
### Common options

| Flag | Default | Description |
|------|---------|-------------|
| `--franka-side` | `right` | Which arm (`left` / `right`) |
| `--hand-type` | `right` | Which hand to track |
| `--retargeting-type` | `dexpilot` | Retargeting algorithm |
| `--pos-scale` | `1.0` | Scale wrist position deltas (increase for larger movements) |
| `--protocol` | `EtherCAT` | XHand connection (`EtherCAT` / `RS485`) |
| `--no-display` | off | Disable the OpenCV preview window |
| `--camera-serial` | auto | RealSense serial number to bind. Auto-selects first D435/D435i if omitted |
| `--kp` | `100` | XHand position-loop proportional gain (per-finger; higher = stiffer) |
| `--kd` | `0` | XHand derivative gain (damping) |
| `--tor-max` | `300` | XHand per-finger torque/current cap applied to all 12 finger commands at startup (lower = softer/weaker grip). |
| `--tactile-port` | none | Serial device for the thumb tactile sensor (e.g. `/dev/ttyUSB1`). Enables tactile-gated pinch detection |
| `--tactile-baud` | `2000000` | Serial baud rate for the tactile sensor |
| `--tactile-threshold` | `200.0` | Sum-of-activations above the calibrated baseline that counts as contact (raise if false positives, lower if light contact is missed; check the live time-series strip) |
| `--pinch-flexion-delay` | `0.0` | Seconds to delay thumb flexion when a pinch starts (abduction moves first) |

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

## Finger Vector Alignment (DexPilot angle prior)

In addition to DexPilot's fingertip distance matching, the optimizer supports an optional
**thumb-vs-finger angle prior** that nudges each finger's direction vector toward a target angle
relative to the thumb. This is useful when the raw retargeting produces poses that are
geometrically valid but look wrong (e.g. thumb/index misalignment under noisy hand detection).

Configured in the retargeting YAML (e.g. `src/dex_retargeting/configs/teleop/xhand_right_dexpilot.yml`).

### Concepts

- **Direction vector** for a finger = `end_link_pos − base_link_pos` in the robot base frame,
  computed via pinocchio FK at the current qpos.
- A URDF link's origin sits at the joint that connects it to its parent. So choosing link names
  picks which *segment* of the finger you want the vector to represent:
  - `bend_link → rota_link1` — the abduction socket (short stub, not aligned with the finger).
  - `rota_link1 → rota_link2` — the **proximal phalanx** ("lower half of the finger").
  - `rota_link2 → rota_tip` — the **distal phalanx** ("upper half of the finger"). Recommended
    for "which way does the fingertip point" priors.
- **Loss per pair** = `weight * (cos(angle_between_vectors) − cos(target_angle_deg))²`. Zero at
  the target angle, symmetric on either side.
- **Per-pair pinch gating**: each angle term is auto-matched to a finger by keyword
  (`index`/`mid`/`ring`/`pinky`) in its `finger_base_link_name` and only activates when *that*
  thumb-finger pair is currently pinched (the corresponding `self.projected[i]` flag is True).
  This prevents a thumb-middle pinch from dragging the index finger inward via the index
  prior. Combine with tactile gating (below) for additional robustness.

### YAML schema

```yaml
# Shared thumb direction (used for every pair)
thumb_base_link_name: "right_hand_thumb_rota_link2"
thumb_end_link_name:  "right_hand_thumb_rota_tip"

# One entry per thumb-vs-finger pair. Add as many as you need.
thumb_finger_angle_pairs:
  - finger_base_link_name: "right_hand_index_rota_link2"
    finger_end_link_name:  "right_hand_index_rota_tip"
    weight:    0.3        # strength of this term (0 disables it)
    angle_deg: 40.0       # desired thumb↔index angle
  - finger_base_link_name: "right_hand_mid_link2"
    finger_end_link_name:  "right_hand_mid_tip"
    weight:    0.3
    angle_deg: 50.0
  - finger_base_link_name: "right_hand_ring_link2"
    finger_end_link_name:  "right_hand_ring_tip"
    weight:    0.3
    angle_deg: 60.0
  - finger_base_link_name: "right_hand_pinky_link2"
    finger_end_link_name:  "right_hand_pinky_tip"
    weight:    0.3
    angle_deg: 70.0
```

### Tuning guide

| I want… | Do this |
|---------|---------|
| Disable a pair | Set its `weight: 0` (or remove the entry) |
| Stronger pull toward target angle | Raise `weight` (e.g. `0.5`–`1.0`). Too high fights the fingertip-matching loss and distorts grasps |
| Finger-pointing direction (natural) | Use `rota_link2 → rota_tip` / `link2 → tip` (distal phalanx) |
| Knuckle direction, immune to distal curl | Use `rota_link1 → rota_link2` / `link1 → link2` (proximal phalanx) |
| All four fingers pulled the same | Give all pairs identical `weight` and `angle_deg` |
| Cupped grasp spread | Spread `angle_deg` from index (smallest) to pinky (largest), e.g. 40° → 70° |

### Legacy single-pair config (backward compatible)

Older YAMLs using the flat `thumb_index_parallel_weight` / `thumb_index_angle_deg` /
`index_base_link_name` / `index_end_link_name` fields still work — they are synthesized into a
single `thumb_finger_angle_pairs` entry at load time. Prefer the list form for new configs.

### Visualizing the chosen vectors

The GLB URDF variant (`assets/robots/hands/xhand/xhand_right_glb.urdf`) attaches small red
spheres to each `*_tip_extended` link, so running
`example/vector_retargeting/xhand_retarget_with_sim.py` shows them live in a Sapien window.
If you want to see the intermediate `link2` / `rota_link2` frames, add matching sphere
visuals to those links in the GLB URDF.

---

## Pinch-Detection Enhancements

DexPilot's pinch state lives in `optimizer.projected[:num_fingers-1]` — one bool per
thumb-finger pair, set True when the human fingertip distance drops below `project_dist`
and cleared when it rises above `escape_dist` (hysteresis). Several optional behaviors hook
into that flag.

### Pinch abduction reward (DexPilot only)

Pulls the thumb abduction joint (`*_thumb_bend_joint`, the joint that swings the thumb
across the palm) wider open whenever any thumb-finger pinch is active. The optimizer is
already trying to minimize fingertip-to-thumb distance; this term encourages it to do so
with the thumb opposed rather than tucked.

```yaml
# In the retargeting YAML, alongside project_dist / escape_dist:
pinch_abduction_reward_weight: 0.5    # 0 disables. Try 0.2–0.7.
# pinch_abduction_joint_name: ...     # optional override; auto-detects "*thumb*bend*"
```

Mechanism: when any pinch is detected, `loss -= weight * thumb_bend_qpos`, with a constant
`-weight` added analytically to the joint's gradient slot. The joint's URDF upper limit
(1.83 rad ≈ 105° on XHand right) caps how far it opens.

### Joint limit overrides

YAML-driven per-joint clamping that runs after URDF limits. Set `[a, a]` to freeze a joint
at value `a`. Example — disable the index finger's horizontal (abduction) movement so it
only flexes in/out:

```yaml
joint_limit_overrides:
  right_hand_index_bend_joint: [0.0, 0.0]
```

Joint names must appear in `target_joint_names`. The override is applied to both nlopt's
bounds and the warm-start clamp, so the joint stays put across iterations.

### Tactile-gated pinch (AND with geometric)

When configured, all thumb-finger pinches additionally require a thumb tactile contact
signal — `pinch = geometric_distance < project_dist  AND  tactile_active`. This eliminates
false positives when fingers pass close together without actually touching.

```bash
python teleop/teleop_xhand.py --camera-serial 243322070263 \
    --tactile-port /dev/ttyUSB1 --tactile-threshold 20
```

The reader (`teleop/tactile_reader.py`) opens the 3D-ViTac Arduino firmware on the given
serial port at `--tactile-baud` (default 2 Mbaud), calibrates a median baseline over 30
frames at startup, then continuously reports `is_in_contact()` = True whenever the
**sum** of (clipped, non-negative) baseline-subtracted activations across all 256 taxels
exceeds `--tactile-threshold`. Sum is more robust to single-taxel noise than peak and
rises proportionally with contact area — but the threshold is on the sum itself, not a
single taxel, so its appropriate value is much higher (often a few hundred to a few
thousand depending on contact intensity). The teleop loop pushes the latest flag into
the optimizer via `set_tactile_thumb_contact()` before each retarget call. Tactile gating
also flows through to all the pinch-gated features above (abduction reward, angle priors,
flexion delay).

A live heatmap of the 16×16 activation map is shown in a separate cv2 window labeled
"Tactile" whenever the reader is enabled and `--no-display` is not set. The window border
turns green when contact is detected, and the **sum** of activations is overlaid at the
top. A rolling time-series strip below the heatmap plots the sum value over the last
~200 samples (green line, auto-scaled y-axis) with the contact threshold drawn as a
dashed yellow line for reference.

The XHand built-in tactile is *not* used here — this hooks the external Arduino-based
sensor mounted on the thumb pad. See `Tactile_Sensing_Firmware/readme.md` for the firmware.

### Pinch flexion delay (abduction-first sequencing)

On the rising edge of any thumb-finger pinch, snapshot the thumb flexion joints
(`*_thumb_rota_joint1` and `*_thumb_rota_joint2`) at their pre-pinch values, then linearly
ramp toward the optimizer target over `--pinch-flexion-delay` seconds. The abduction joint
is *not* delayed, so the thumb opposes first and curls in second — closer to natural
human pinch sequencing.

```bash
python teleop/teleop_xhand.py --camera-serial 243322070263 \
    --pinch-flexion-delay 0.3
```

Try 0.2–0.5 s. The optimizer's internal `last_qpos` is unchanged — only the value sent to
hardware is delayed — so warm-starting and convergence remain consistent.

---

## Force / Stiffness Control

XHand's per-finger PD controller is exposed via three CLI flags on both teleop scripts.
They are applied identically to all 12 finger commands at startup.

| Flag | Default | Effect |
|---|---|---|
| `--kp` | 100 | Position-loop proportional gain. Higher = stiffer (resists being pushed off target). Lower = more compliant. |
| `--kd` | 0 | Damping. Raise (e.g. 5–10) if you see oscillation when grasping objects. |
| `--tor-max` | 300 | Torque/current cap. The most direct force limit — the motor will simply stop pushing once it hits this. |

Common adjustments:
- **Softer grasp / safer for fragile objects** — lower `--tor-max` to 150–200.
- **Stronger grasp** — raise `--tor-max` to 380 (full strength used in `xhand_control_example.py`).
- **Compliant fingers** (give way under load) — lower `--kp` to ~50, optionally raise `--kd` slightly.

`--kp`, `--kd`, and `--tor-max` are static — set once at startup and shared across all
12 fingers. There is no per-frame modulation of `tor_max`; the tactile signal feeds
**force injection via the position goal** (next section) instead.

### DexForce-style force injection (gated on pinch)

While a pinch is active and `--tactile-port` is set, the position goal of three
flexion joints is shifted by Δq = τ_des / kp so the existing PD loop (`τ = kp·(q_goal −
q_current)`) outputs a force proportional to tactile contact. Inspired by DexForce
(Chen et al., 2025): `xf = xo + kf · f`, in joint space with `kf = 1/kp`.

```
excess  = max(0, tactile.last_sum_activation() - tactile.threshold)
τ_des   = excess * tactile_torque_scale       # desired joint torque
Δq      = τ_des / kp                          # position-goal offset
q_goal  = q_current + Δq                      # commanded each frame
```

`q_current` is read fresh from the hand each loop iteration via
`XHandController.read_positions()`. `kp` is the static `--kp` value from CLI.

Affected joints (`TACTILE_MODULATED_INDICES = (2, 11)`):

- xhand 2 — `right_hand_index_joint2` (index distal flexion)
- xhand 11 — `right_hand_thumb_rota_joint2` (thumb distal flexion)

Other joints are sent the optimizer's position output unchanged.

**Tuning:** with `kp = 100` and a typical peak `excess ≈ 500`, a `tactile_torque_scale =
0.05` gives `τ_des = 25` → `Δq = 0.25 rad ≈ 14°` of overshoot, which feels firm. Raise
the scale for stronger grip, lower for gentler.

**Outside pinch** — no override, position goal follows the optimizer normally.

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

**`AttributeError: module 'serial' has no attribute 'Serial'`**
→ The wrong `serial` package is shadowing `pyserial`. Run
`pip uninstall -y serial && pip install --force-reinstall pyserial`.

**Tactile sensor not receiving data**
→ Wrong serial port. Run `ls /dev/ttyUSB* /dev/ttyACM*` and `dmesg | tail -20` after
unplugging/replugging the Arduino — the kernel prints which `ttyUSB*` it bound to. Pass
the right device via `--tactile-port`. If `Permission denied`, add yourself to dialout:
`sudo usermod -aG dialout $USER` (then log out and back in).

**Pinch never triggers with tactile gating on**
→ Either the tactile threshold is too high (lower `--tactile-threshold`, e.g. to 10),
calibration captured the sensor under load (recalibrate by restarting), or the geometric
distance never closes below `project_dist`. Run without `--tactile-port` to confirm the
geometric pinch alone fires; if it does, the tactile side is the issue.
