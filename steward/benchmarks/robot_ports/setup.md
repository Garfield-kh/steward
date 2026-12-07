# Setup

Each port runs in its benchmark's own Python environment; Steward runs in its own. The versions below are the ones `MEASURED.md` was measured with (Python 3.11).

| Port | Packages | Environment variables the port reads |
|---|---|---|
| `calvin_port.py` | calvin_env (task_D_D), pybullet (API 202010061), hydra 1.3.2, numpy 1.26.4 | `CALVIN_ENV_ROOT` (the calvin_env checkout), `--base` / `CALVIN_BASE` (directory with the task_D_D `merged_config.yaml`), `--jobs` (JSON of the validation start states per job), `CV_IMG` [200], `CV_CAMERAS` [static] |
| `libero_port.py` | LIBERO, robosuite 1.4.1, mujoco 2.3.7, numpy 1.26.4 | `LB_IMG` [128], `MUJOCO_GL` (`egl` on GPU hosts, `osmesa` on CPU hosts) |
| `vlabench_port.py` | VLABench, dm_control 1.0.22, mujoco 3.2.2 | `VLABENCH_ROOT`, `VB_IMG` [480], `VB_CAMERAS` [forward,left], `MUJOCO_GL` |
| `maniskill2_port.py` | ManiSkill2 0.5, SAPIEN 2.2.2, numpy 1.26.4 | `MS_IMG` [128] |
| `metaworld_port.py` | metaworld 3.0.0, mujoco 3.3.2, numpy 2.2.6 | `MW_IMG` [480], `MW_CAMERAS` [corner,gripperPOV], `MUJOCO_GL` |

Every port reads `STEWARD_BODY` and `STEWARD_PROFILE_PATH` (the body's profile in `steward/embodiments/generated/`); the LIBERO port refuses an episode whose `agentview` camera is more than 1 mm from the profile's pose (the floor arena of libero_object places it differently, hence `libero-mounted-panda-floor`). `planar_bridge.py` needs only numpy and runs in the port's environment.

`STEWARD_BENCH_RENDERER` [native] selects the renderer. `native` is the benchmark's own renderer and the setting comparable with official numbers. `torch_render` (LIBERO, VLABench, MetaWorld) renders the same MuJoCo scene on an NPU in `render_sidecar.py`, a separate process given by `LB_SIDE_PY` / `LB_SIDE_PYTHONPATH`, with `NPU_DEVICE` naming the card; its images differ from the native renderer's and its results are reported separately.

## Regenerating the bodies

```sh
python steward/tools/embodiment_from_model.py calvin-panda --out /tmp/gen        # likewise libero-mounted-panda, vlabench-franka, maniskill2-panda, metaworld-sawyer
python steward/benchmarks/robot_ports/tools/camera_size.py /tmp/gen/calvin-panda.yaml calvin-panda.yaml 200 "CALVIN static camera 200x200"
python steward/benchmarks/robot_ports/tools/calvin_reach_probe.py $CALVIN_BASE jobs.json lift_red_block_table__r00 cv_reach.json   # in the CALVIN environment
python steward/benchmarks/robot_ports/tools/mask_envelope.py calvin-panda.yaml cv_reach.json calvin-panda.yaml
python steward/benchmarks/robot_ports/tools/metaworld_planar_profile.py /tmp/gen/metaworld-sawyer.yaml metaworld-sawyer.yaml
```
