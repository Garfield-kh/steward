# Measured

Host: aarch64, CPU physics and native CPU rendering for every benchmark (MuJoCo through OSMesa, PyBullet, SAPIEN through Mesa lavapipe). Observation sizes are the official ones listed in `README.md`.

## Connection check (`run_smoke.sh`, brain-free)

| Benchmark | Episode | Cameras | Planar encoders | Frames (RGB, depth) | Arm command lift +0.05 m (before -> after) | Base translation | Evaluator record | Result |
|---|---|---|---|---|---|---|---|---|
| CALVIN | `lift_red_block_table__r00` | `static` | yes | yes | 0.3313 -> 0.3809 | HTTP 400 | yes | pass |
| LIBERO | `libero_spatial` task 0 init 0 | `agentview`, `robot0_eye_in_hand` | yes | yes | 0.2623 -> 0.3079 | HTTP 400 | yes | pass |
| VLABench | `select_toy` episode 0 | `forward`, `left` | yes | yes | 0.4319 -> 0.4783 | HTTP 400 | yes | pass |
| ManiSkill2 | `LiftCube-v0` seed 0 | `base_camera` | yes | yes | 0.1689 -> 0.2176 | HTTP 400 | yes | pass |
| MetaWorld | `bin-picking-v3` variant 0 | `corner`, `gripperPOV` | yes | yes | 0.1501 -> 0.2012 | HTTP 400 | yes | pass |

## Episodes with Steward

Steward from this branch (`steward ego --body <id>`) with its Ego Harness on a DeepSeek model (`effort low`), at most 12 or 30 model calls and 600 or 1200 s per episode, one official episode per run.

| Benchmark | Episodes | Successes | Where the episodes ended |
|---|---|---|---|
| CALVIN | 12 | 0 | `pick` stops before its approach pose: the arm holds reach 0.333-0.336 m of the commanded 0.366 m; earlier runs asked for lift 0.85 m, above CALVIN's measured ceiling |
| LIBERO | 10 | 0 | `pick` asks for lifts below the table (0.003 m, 0.051 m) and the arm stops on it; in other episodes no object is perceived at 128x128 |
| VLABench | 10 | 0 | `pick` asks for reach 0.360 m and the arm stays at 0.227-0.228 m; playing cards are not perceived |
| ManiSkill2 | 7 | 0 | no object candidate at 128x128; no arm motion in 6 episodes |
| MetaWorld | 1 | 0 | the cube is perceived (`green_cube`); the call budget ends before a skill runs |

Model-side tools that need a camera named `head_camera` (`ego_camera_calibration`, `ego_gripper_pose`) fail on these bodies, whose cameras carry the benchmark's names.
