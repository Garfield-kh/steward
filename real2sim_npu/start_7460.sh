#!/usr/bin/env bash
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
cd /data/home/g00826954/projects/real2scene_npu13
while true; do
  /data/home/g00826954/miniconda3/envs/ta_sam3/bin/python -u /data/home/g00826954/projects/real2scene_npu13/sim_control_server.py
  sleep 1
done
