#!/usr/bin/env bash
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export SAM3_URL="http://127.0.0.1:18461"
export REAL2SIM_NPU13_URL="${REAL2SIM_NPU13_URL:-http://127.0.0.1:7450}"
# The resident 7430 deployment predates this repository rename.
export REAL2SCENE_NPU13_URL="$REAL2SIM_NPU13_URL"
export AR2S_OUT_ROOT="/data/home/g00826954/projects/real2scene_npu13/workspace/outputs"
export PYTHONPATH="/data/home/g00826954/projects/real2scene_npu13/workspace/ar2s_npu_service:/data/home/g00826954/ab_toolbox_1207/tree_stock/steward/src"
cd /data/home/g00826954/projects/real2scene_npu13/workspace/ar2s_npu_service
while true; do
  echo "[start_7430] starting uvicorn at $(date)"
  /data/home/g00826954/miniconda3/envs/ta_sam3/bin/python -u -c "import uvicorn, server; uvicorn.run(server.app, host=\"127.0.0.1\", port=7430)"
  echo "[start_7430] uvicorn exited with $?, restarting in 1s..."
  sleep 1
done
