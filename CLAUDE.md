# robot_arm_ws: kridtbot's weeding arm (high-level ROS 2 software)

High-level software for the 5-DOF weeding arm (+ gripper) mounted on **kridtbot**, the weeding rover in
`~/kridtbot_ws` (read its CLAUDE.md for the rover, the mission and the hardware table). ROS 2 **Jazzy**,
colcon. Started as Benjamin-Hedeby's bachelor project (Aarhus University); GitHub
`Benjamin-Hedeby/robot_arm_ws` (**public**). **Tell Benjamin before pushing** anything to it.

This machine (`gunnar-MP200`, 192.168.1.101) is the rover's Mini PC. Low-level arm control (motors,
encoders, gripper, ToF sensor, the arm's `robot_state_publisher`) runs on a **Raspberry Pi** from a separate
repo ("RPI-Code", `arm.launch.py`, namespace `/arm`), reached over the network on `ROS_DOMAIN_ID=42` (set in
`~/.bashrc`). With the Pi up, sending a goal moves the real arm.

## Build and run

```bash
source /opt/ros/jazzy/setup.bash
cd ~/robot_arm_ws
colcon build --symlink-install --packages-skip robot_arm_interfaces   # everything but the interfaces
colcon build --packages-select robot_arm_interfaces                   # interfaces: never with --symlink-install
source install/setup.bash
ros2 launch robot_arm_description arm_bringup.launch.py              # headless, namespaced, real hardware
```

`robot_arm_interfaces` was built without `--symlink-install`; building it with the flag fails
(`existing path cannot be removed: Is a directory`). Either keep the split above or delete its `build/` and
`install/` folders first.

Normally this workspace is not launched by itself: kridtbot's `main.launch.py` includes `arm_bringup.launch.py`
(source this workspace **before** `~/kridtbot_ws/install/setup.bash`).

One weed cycle by hand:

```bash
ros2 action send_goal /arm/remove_weed robot_arm_interfaces/action/RemoveWeed "{search_timeout_s: 10.0}" --feedback
ros2 service call /arm/remove_weed/_action/cancel_goal action_msgs/srv/CancelGoal "{}"   # Ctrl+C does NOT cancel
```

Without hardware, on an isolated domain (fake_arm stands in for the Pi and the camera; never with the real Pi on
the same domain, both would publish `/arm/joint_states`):

```bash
ROS_DOMAIN_ID=77 ros2 launch robot_arm_description arm_bringup.launch.py fake_hardware:=true
ros2 param set /arm/fake_arm hard_floor_z -0.49   # -> PLUNGE_BLOCKED
ros2 param set /arm/fake_arm max_detections 0     # -> NO_WEED_FOUND
ros2 param set /arm/fake_arm max_detections 2     # -> LOST_TARGET
```

`rviz_robot_cam.launch.py` / `rviz_robot.launch.py` are bench/visualisation launches for a laptop with a screen
(unnamespaced topics, RViz, joint_state_publisher_gui). They don't reach the Pi's namespaced topics.

## Packages in `src/`

- **robot_arm_control**: the arm's brain.
  - `task_controllerV2.py` (executable `task_controller`): FSM + `RemoveWeed` action server, 100 Hz loop.
    `task_controller.py` is the old version, not installed as an executable.
  - `live_ik_streamer.py`: `/desired_tcp_pose_euler` `[x,y,z,roll,pitch,yaw]` -> IK -> `/arm_controller/commands`.
    Also takes `/desired_joint_positions` (skips IK; used for return-to-scan moves). Rejects poses outside
    `JOINT_LIMITS` (throttled error log).
  - `configuration.py`: DH table (Craig's modified DH; A1 0.0435, A2 0.300, D4 0.389, D6 0.203), joint limits,
    camera offset from frame 6 (0, 0.051, -0.136 m). Shared by FK, IK and kridtbot's mission (it imports the FK).
  - `ForwardKinematics.py`, `InverseKinematics.py` (geometric, 6-value pose, 5 physical joints; joint 6 always 0).
  - `VisionTransform.py` / `VisionTransformV2.py`: camera -> base frame with camera-IMU tilt correction.
    **The task controller imports V1** (has a hard-coded -0.02/+0.01 m x/y fudge and keeps FK yaw differently);
    `fake_arm` imports V2. Check which one before "fixing" either.
  - `detections_republish.py`: YOLO chain, `/oak/nn/spatial_detections` -> averaged `/weed_location_cam_frame`.
  - `fake_arm.py`: hardware + camera stand-in (parameters `weed_x/y/z`, `view_radius`, `max_detections`,
    `hard_floor_z`, `max_joint_speed`, ...).
  - `IK_square_test.py`, `rviz_translator.py`: bench tools.
- **robot_arm_interfaces**: `action/RemoveWeed.action` (goal `search_timeout_s`, result `outcome` EXTRACTED /
  NO_WEED_FOUND / LOST_TARGET / UNREACHABLE / PLUNGE_BLOCKED / ARM_FAULT / CANCELED + `message` + `weed_position`,
  feedback `state`).
- **robot_arm_description**: `robot.urdf` (Onshape export, `config.json`), meshes in `assets/`, launch files,
  `params/camera_yolo8s.yaml` (OAK-D config, despite the name no NN on the camera), `params/custom_calib.json`,
  the old YOLOv8s blob, and `models/weeds_yolo11n_832_openvino_model/` (11 MB, installed with the package).
- **orange_detections**: the HSV detector. Name is historical (it started on an orange test spike); it now
  filters **green**. `orange_detections` (continuous) + `detections_republish_orange` (triggered averaging).
  `orange_detections_test.py` has its own trigger gate and would fight the republisher; don't launch them together.
- **spatial_detector**: `yolo_detector` (host-side YOLO11n with OpenVINO, publishes the same
  `/oak/nn/spatial_detections` the on-camera network did), `spatial_overlay`, `spatial_visualizer`,
  `image_stream` (MJPEG browser view, stdlib only, port 8080; kridtbot's `main.launch.py` starts it).
- **collision_avoidance**: A* in C-space + string pulling. Not implemented/used.
- **controller_joint_test**: joint-by-joint bench test.

## arm_bringup.launch.py

- Everything is remapped under `/arm/...` and the camera under `/oak_arm/...`, so nothing collides with the
  rover. The nodes hard-code **absolute** topic names (`/joint_states`, `/weed_location_cam_frame`, ...), so a
  namespace on the Node does nothing for them: add an explicit remap for every new topic. Only the action name
  is relative (`namespace='arm'` -> `/arm/remove_weed`).
- depthai's camera URDF publisher is remapped from `/robot_description` to `/oak_arm/robot_description` (a
  `SetRemap` in a `GroupAction`), otherwise it overwrites the rover's URDF.
- Arguments: `fake_hardware` (false), `detector` `hsv` (default) | `yolo`, `yolo_python`
  (`~/kridtbot_ws/.venv/bin/python`, which has ultralytics + openvino; the node runs via `prefix`).
- Both detector chains end at `/arm/weed_location_cam_frame` (geometry_msgs/Point, camera frame); the task
  controller can't tell them apart. Measurement is pulled with `/arm/trigger_measurement` (Int32 = number of
  samples: 2 while sweeping, 20 to confirm).
- HSV chain: x/y from the camera, z = ToF `/arm/range` - 0.019 m, +-0.3 m x/y outlier filter. Overlay on
  `/arm/orange_tracker/detection_overlay`.

## Task controller (FSM)

IDLE -> (goal) STARTUP -> SCAN_SWEEP <-> SCAN_CONFIRM -> ALIGNING_XY -> FINAL_SCAN -> APPROACHING -> PLUNGING ->
GRASPING -> EXTRACTING -> DONE -> IDLE. Failures and cancels go through RETREATING (back to the scan pose) before
the result is sent.

Tunables are attributes in `__init__` (not ROS parameters): `target_tolerance_m` 0.01, `hover_offset_z_m` 0.10,
`plunge_depth_m` 0.04, `tcp_speed_m_s` 0.08, `joint_speed_rad_s` 0.25. Sweep: arc radius 0.5 m, -30..+30 deg,
z 0.10, 20 s round trip. Search timeout defaults to one sweep (20 s), overridable per goal; final scan 8 s.

- No home/rest pose: every cycle ends at the scan pose (sweep start, -30 deg), also after NO_WEED_FOUND.
- Return-to-scan moves go through joint space (`/desired_joint_positions`), not a straight TCP line.
- Rejects goals while busy or before the first `/arm/joint_states`.
- CSV log `weed_locations_base_frame_10.csv` is opened in the **current working directory**, which is why copies
  are lying around (`~/kridtbot_ws`, `~/robot_arm_ws`, `src/robot_arm_control/robot_arm_control/`). Don't commit
  new ones.
- kridtbot's mission also drives the arm directly (its look pose on `/arm/desired_tcp_pose_euler`) while the task
  controller is idle; the task controller publishes nothing in IDLE, so they don't fight.

## Camera

OAK-D S2, MXID `19443010B186F81200`, pinned by `camera.i_mx_id`, driver name `oak_arm`, RGBD, 1080P at 20 fps,
depth aligned to RGB, IMU on. `i_nn_type: none`; the on-camera `nn:` block is commented out (see the weed-network
notes in kridtbot's CLAUDE.md: the 832 blob doesn't fit the RVC2, 640 runs at ~1.5 detections/s).

- Subscribe to camera images with **RELIABLE** QoS, depth 1-2. Best effort drops whole 1280x720 frames.
- Never write a find-pkg-share substitution in a comment of a depthai params file: it is evaluated there too.
- depthai-ros takes the blob path only from the JSON's `model` block, so `CMakeLists.txt` fills the absolute path
  into `params/yolo8s.json.in` at build time.

## Conventions and gotchas

- Comments explain *why* (measured values, observed failures). Keep that style.
- Commit messages: imperative sentence describing the behaviour change (see `git log`).
- `src/robot_arm_description/.env` holds **Onshape API keys** (for the URDF export). Untracked and git-ignored
  since `42d3de2` (2026-11-27), but they are still in older commits on the public GitHub repo, so they must be
  revoked in Onshape (Benjamin's account). Don't copy its contents anywhere.
- The README is partly outdated (says the NN runs on the camera; it doesn't any more).
- `pkill -f <pattern>` matches its own shell when the pattern is in the same command; use `pkill -f "[y]olo_detector"`.
- Don't let a `pip install` into `~/kridtbot_ws/.venv` upgrade numpy (must stay `<2`, or `cv_bridge` breaks).

## Git state (2026-11-27)

- Working branch `action-server`, pushed 2026-11-27. lucasbrendborg3's commits on it: host-side YOLO + browser
  camera view, green detector tuned for dark leaves + median depth over the box (2026-11-20), stop tracking the
  Onshape `.env` and this CLAUDE.md (2026-11-27). Tell Benjamin before pushing further changes.
- `origin/main` is at 4b9aef9 (Benjamin's last commit), behind `action-server`; local `main` is stale (fast-forward
  it before using it).
- `origin/bachelor-snapshot`: snapshot of uncommitted work from the old dev PC.
- Untracked: `src/robot_arm_control/robot_arm_control/weed_locations_base_frame_10.csv` (a log, leave out).
