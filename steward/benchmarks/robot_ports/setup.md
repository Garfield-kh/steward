# Setup

Each port runs in its benchmark's own Python environment; Steward runs in its own. The versions below are the ones `MEASURED.md` was measured with (Python 3.11).

| Port | Packages | Environment variables the port reads |
|---|---|---|
| `calvin_port.py` | calvin_env (`task_D_D`), pybullet (API 202010061), hydra 1.3.2, numpy 1.26.4 | `CALVIN_ENV_ROOT` (the calvin_env checkout), `--base` / `CALVIN_BASE` (directory with `task_D_D` `merged_config.yaml`), `--jobs` (JSON of validation start states per job), `CV_IMG` [200], `CV_CAMERAS` [static] |
| `libero_port.py` | LIBERO, robosuite 1.4.1, mujoco 2.3.7, numpy 1.26.4 | `LB_IMG` [128], `MUJOCO_GL` (`egl` on GPU hosts, `osmesa` on CPU hosts) |
| `libero_plus_port.py` | LIBERO-Plus, robosuite 1.4.1, mujoco 2.3.7, numpy 1.26.4 (ImageMagick for Sensor Noise tasks) | `LIBERO_CONFIG_PATH`, `LB_IMG` [128], `LB_FRAME_DT` [0.5], `MUJOCO_GL` |
| `libero_pro_port.py` | LIBERO-PRO (or stock LIBERO + `adapter.libero.pro` suite registrar), robosuite 1.4.1, mujoco 2.3.7, numpy 1.26.4 | `LIBERO_CONFIG_PATH`, `LB_IMG` [128], `LB_FRAME_DT` [0.5], `MUJOCO_GL` |
| `vlabench_port.py` | VLABench, dm_control 1.0.22, mujoco 3.2.2 | `VLABENCH_ROOT`, `VB_IMG` [480], `VB_CAMERAS` [forward,left], `MUJOCO_GL` |
| `maniskill2_port.py` | ManiSkill2 0.5, SAPIEN 2.2.2, numpy 1.26.4 | `MS_IMG` [128] |
| `maniskill3_port.py` | mani_skill 3.0.1, SAPIEN 3.0.3, gymnasium 0.29.1, numpy 1.26.4 | `MS3_IMG` [128], `MS3_CAMERAS` [base_camera], `MS3_SIM_BACKEND` [cpu], `MS3_RENDER_BACKEND` [auto], `MS3_LANG` [task default] |
| `metaworld_port.py` | metaworld 3.0.0, mujoco 3.3.2, numpy 2.2.6 | `MW_IMG` [480], `MW_CAMERAS` [corner,gripperPOV], `MUJOCO_GL` |
| `robotwin_port.py` | RoboTwin 2.0 (`aloha-agilex`), SAPIEN 3.0.3, mplib 0.2.1, numpy 1.26.4 (CuRobo optional; expert planner stubbed when absent) | `RT_ROBOTWIN_ROOT` (required), `RT_BODY_YAML` / `STEWARD_PROFILE_PATH`, `RT_TASK_CONFIG` [demo_clean], `RT_INSTRUCTION_TYPE` [unseen], `RT_SEEDS` [check], `RT_SEED_GROUP` [0], `RT_SEED_RECHECK` [auto], `RT_CAMERAS` [head_camera,left_camera,right_camera], `RT_CPU_SHADER` [unset], `RT_CPU_SHADOWS` [1] |
| `aloha_port.py` | gym-aloha 0.1.1, dm_control 1.0.14, mujoco 2.3.7, numpy 1.26.4 | `ALOHA_CAMERAS` [top], `ALOHA_W` [640], `ALOHA_H` [480], `ALOHA_FRAME_DT` [0.5], `ALOHA_LANG` [task default], `MUJOCO_GL` |
| `molmospaces_port.py` | molmo-spaces 0.2.9, mujoco 3.5.0, molmospaces_resources 0.0.2, offline `nltk_data` | `MLSPACES_ASSETS_DIR` (local assets dir, required unless `--allow-download`), `NLTK_DATA` (offline corpora), `MS_CAMERAS` [all official episode cameras], `MS_POLICY_DT_MS` [66.0], `MS_FRAME_DT` [0.5], `MUJOCO_GL` |

Every port with a generated Steward body reads `STEWARD_BODY` and `STEWARD_PROFILE_PATH` (the body's profile in `steward/embodiments/generated/`). The LIBERO, LIBERO-Plus (except Camera Viewpoints perturbation tasks), and LIBERO-PRO ports refuse an episode whose `agentview` camera is more than 1 mm from the profile's pose (the floor arena of `libero_object` places it differently, hence `libero-mounted-panda-floor`).

The eight single-arm planar-bridged ports run behind `planar_bridge.py`, which needs only `numpy` and runs in the port's environment. `robotwin_port.py`, `aloha_port.py`, and `molmospaces_port.py` run directly as joint/gripper ports without `planar_bridge.py`. `aloha_port.py` and `molmospaces_port.py` do not require a generated Steward body profile yet (`aloha_port.py` serves dual-arm VX300s, while Steward's generated-body loader currently supports single-arm `grid` and dual-arm AgileX `piper` bodies; `molmospaces_port.py` ships port-only for now).

`STEWARD_BENCH_RENDERER` [native] selects the renderer. `native` is the benchmark's own renderer and the setting comparable with official numbers. `torch_render` (LIBERO, LIBERO-Plus, LIBERO-PRO, VLABench, MetaWorld, ALOHA, MolmoSpaces) renders the same MuJoCo scene on an NPU in `render_sidecar.py`, a separate process given by `LB_SIDE_PY` / `LB_SIDE_PYTHONPATH`, with `NPU_DEVICE` naming the card; its images differ from the native renderer's and its results are reported separately.

## Regenerating the bodies

```sh
python steward/tools/embodiment_from_model.py calvin-panda --out /tmp/gen        # likewise libero-mounted-panda, vlabench-franka, maniskill2-panda, maniskill3-panda, metaworld-sawyer, robotwin-aloha-agilex
python steward/benchmarks/robot_ports/tools/camera_size.py /tmp/gen/calvin-panda.yaml calvin-panda.yaml 200 "CALVIN static camera 200x200"
python steward/benchmarks/robot_ports/tools/calvin_reach_probe.py $CALVIN_BASE jobs.json lift_red_block_table__r00 cv_reach.json   # in the CALVIN environment
python steward/benchmarks/robot_ports/tools/mask_envelope.py calvin-panda.yaml cv_reach.json calvin-panda.yaml
python steward/benchmarks/robot_ports/tools/metaworld_planar_profile.py /tmp/gen/metaworld-sawyer.yaml metaworld-sawyer.yaml
```
