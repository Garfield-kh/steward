# Steward robot ports: CALVIN, LIBERO, VLABench, ManiSkill2, MetaWorld

Each port starts one official episode of its benchmark and serves Steward's robot-port HTTP API (`/identity`, `/sensors`, `/sensors/kinematics`, `/sensors/rgbd`, `/command`, `/clock/wait`, ...) on top of it. Scene, robot, physics, controller, cameras, tasks and success check are the benchmark's.

| Benchmark | Port | Body (`steward ego --body`) | Episode | Observation (official) | Action (official) |
|---|---|---|---|---|---|
| CALVIN (env D) | `calvin_port.py` | `calvin-panda` | `--jobs jobs.json --job <task>__r<k>` (task_D_D validation start states) | static camera 200x200 | absolute TCP pose + gripper (`robot.apply_action`), official per-step limits |
| LIBERO | `libero_port.py` | `libero-mounted-panda` (`libero-mounted-panda-floor` for libero_object) | `--suite --task-id --init` (official init states) | `agentview`, `robot0_eye_in_hand` 128x128 | OSC_POSE delta + gripper |
| VLABench | `vlabench_port.py` | `vlabench-franka` | `--track --task --episode` (evaluation track JSON) | scene cameras `forward`, `left` 480x480 | grip-site pose through the evaluator's IK (`get_qpos_from_ee_pos`) to joint targets, finger targets |
| ManiSkill2 0.5 | `maniskill2_port.py` | `maniskill2-panda` | `--env LiftCube-v0|StackCube-v0 --seed` | `base_camera` 128x128 | `pd_ee_delta_pose` + gripper |
| MetaWorld v3 | `metaworld_port.py` | `metaworld-sawyer` | `--task <name>-v3 --variant` | `corner`, `gripperPOV` 480x480 | mocap xyz delta + gripper |

Success is the benchmark's own check after every step, written to `$STEWARD_EVAL_FD` (or `<out>/eval.json`), never to the robot port.

## Running

Start a port through the planar bridge, then point Steward at it:

```sh
cd steward/benchmarks/robot_ports
STEWARD_BODY=calvin-panda STEWARD_PROFILE_PATH=../../embodiments/generated/calvin-panda.yaml \
  python planar_bridge.py calvin_port --jobs jobs.json --job lift_red_block_table__r00 --port 20951 --out run1
steward ego --body calvin-panda --robot-url http://127.0.0.1:20951 ...
```

`run_smoke.sh BENCH [port args]` is a brain-free connection check (identity, cameras, kinematics, one arm command, a refused base translation, the evaluator record). `setup.md` lists the environment of each benchmark.

## Planar bridge

`planar_bridge.py` loads a port and adds what Steward's Ego Runtime expects from a fixed-root generated body:

- Commands in planar terms (`lift`, `reach`, `wrist_yaw`, `wrist_roll`, `wrist_pitch`, and a `base` that only turns the arm's plane) become the port's TCP pose command. The plane turns about the profile's pivot; wrist angle 0 is the tool pointing straight down. A base translation is refused with HTTP 400.
- The planar values are reported next to the real joint encoders.
- Clock: the benchmark steps only while the robot moves (arm still closing in on its commanded pose, gripper settling). While it stands still, a clock wait does not step the benchmark and only Steward's clock advances. Every benchmark step counts against the official horizon; time spent observing and deciding does not.
- Each evaluator record is also sent to `$STEWARD_EVAL_FD` as one JSON line with `lang` and `success_ever`.

## Bodies

The profiles in `steward/embodiments/generated/` are generated from each benchmark's own robot model files by `steward/tools/embodiment_from_model.py`; `generated.sources` records every file read and its sha256. The cameras are listed at the official observation size (`tools/camera_size.py`). Two profiles are narrowed by measurement:

- `calvin-panda`: CALVIN's own IK holds a lower ceiling than the URDF allows (at reach 0.35 m it holds lift 0.70 m, not 0.85 m). `tools/calvin_reach_probe.py` commands tool-down cells through the CALVIN port and `tools/mask_envelope.py` drops the envelope cells above the highest held lift at each reach (`arms[0].envelope.measured`).
- `metaworld-sawyer`: MetaWorld moves the hand by translation only (mocap). `tools/metaworld_planar_profile.py` gives the planar arm a pivot at the centre of the hand's box, a reach out to the largest circle inside the box, the box's lifts, and wrist angles 0 only.

`MEASURED.md` lists what the smoke checks and episodes with Steward reported.
