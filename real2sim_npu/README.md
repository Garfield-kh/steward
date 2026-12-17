# DSH Real2Sim 2.0 + Object-GT-Free Pure-Vision Embodied Control (Ascend 910B3)

> **从原始视频建模**　使用[1214 复现补充](repro_1214/RUNBOOK.md)核对六段实拍、机器人和服务，再启动建模。下方 Quick Start 用于已有模型的控制。展示片和历史通过率均来自原实验。

End-to-end clean-room Real2Sim + embodied control closed loop built on untouched `@deepseek-ai/dsh` and Huawei Ascend 910B3 NPUs (0 CUDA).

## Architecture

1. **Real2Sim 2.0 (Clean-Room DSH -> Pure-3D MuJoCo MJCF)**
   - `server.py` (NPU 0, port `7450`): Hunyuan3D-2.1 (PBR textured mesh generation) + Depth-Anything-V2-Metric (monocular metric depth) + SigLIP-SO400M (visual alignment).
   - `start_sam3_card3.sh` (NPU 3, port `18461`): SAM 3 zero-shot open-vocabulary segmentation (`/api/segment`).
   - `real2sim_22tools_server.py` (CPU + OSMesa, port `7430`): 22-tool clean-room Real2Sim backend with hollow 16-wall + bottom compound containers, 4-stage physical QA (static settle, interpenetration check, drop-ball hollow verification, pure-contact rollout verification), and zero reference leakage (`leaks == 0`).

2. **Object-GT-Free Calibrated Pure-Vision Closed-Loop DSH Control**
   - `sim_control_server.py` (CPU + OSMesa, multi-port `7460` / `7461..7465` for parallel execution): Exposes **only** calibrated `main_cam` + eye-in-hand `wrist_cam` RGB images, real-robot-equivalent proprioception (`robot_tcp_xyz`), workspace camera calibration (`camera_calib`, `wrist_calib`, `table_z`), and NPU 3 SAM 3 (`/segment_sam3`). Strictly **zero** object/goal `xpos` and **zero** `model.xml` paths are ever exposed to the controlling agent.
   - `run_dsh_vision_fast.sh`: Clean-room launcher for an independent `@deepseek-ai/dsh` controlling agent on any scene/seed/port.
   - `eval_independent_controller.py`: 30-episode multi-seed stress test across all 6 scenes (27/30 = 90.0% PASS).
   - `make_3col_video.py`: Generates compact 3-column H.264 showcase videos (`Real | DSH 2.0 Real2Sim | DSH 0-GT Pure-Vision Control`).

## Verification Summary

- **Real2Sim 2.0 Build & Physics QA**: 6/6 scenes PASS (`ep091_v2`, `ep052_v2`, `ep089_v2`, `mustard_v2`, `piper_pink_v2`, `piper_orange_v2`), 16/16 hollow containers drop-ball PASS, 6/6 forensic `leaks == 0`.
- **Independent Multi-Seed Stress Test (with state)**: 27/30 (90.0%) — Franka 20/20 (100.0%), Piper 7/10 (70.0%).
- **Object-GT-Free Pure-Vision Closed-Loop DSH Control**:
  - `ep091_v2` (`seed=3`): **PASS** (`lift_m=0.2249m`, `xy_err_m=0.0085m`, `obstacle_contact_events=0`, `forensic GT leaks=0`, independently verified by Codex).
  - Remaining 5 scenes (`ep052_v2`, `ep089_v2`, `mustard_v2`, `piper_pink_v2`, `piper_orange_v2`): running in parallel across ports `7461..7465` (will be updated upon completion).

## Quick Start

```bash
# Start 5 parallel vision-only sim control servers (1 OS process / OSMesa context per port)
for PORT in 7461 7462 7463 7464 7465; do
  MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa SIM_CTRL_PORT=$PORT \
    python -u sim_control_server.py > logs/server_${PORT}.log 2>&1 &
done

# Run clean-room pure-vision 0-GT DSH controller on ep091_v2 (seed 3)
bash run_dsh_vision_fast.sh ep091_v2 3 7461
```
