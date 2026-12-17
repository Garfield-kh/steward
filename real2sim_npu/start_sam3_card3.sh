#!/usr/bin/env bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export PYTHONPATH="/data/home/g00826954/ab_toolbox_1207/tree_large_eval_ds/steward/npu/src"
export ASCEND_RT_VISIBLE_DEVICES=3
exec /data/home/g00826954/miniconda3/envs/ta_sam3/bin/python -u -m steward_npu.perception.sam3_api_srv \
  --ckpt /data/home/g00826954/models/sam3/sam3.pt --device-type npu --devices 0 --host 127.0.0.1 --port 18461 --memory-fraction 0.45
