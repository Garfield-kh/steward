#!/usr/bin/env bash
set -euo pipefail
SCENE="${1:?usage: run_dsh_vision_fast.sh <scene> <seed>}"
SEED="${2:-3}"
PORT="${3:-7460}"
DSH_BIN="/var/opt/stw_agent_rt/stw_agent_rt_34d883c1d1/dsh/node_modules/.bin/dsh"
NODE_BIN="/var/opt/stw_agent_rt/stw_agent_rt_34d883c1d1/node/bin/node"
export PATH="$(dirname "$NODE_BIN"):$PATH"

RUN_DIR="/data/home/g00826954/projects/real2scene_npu13/cleanroom/ctrl_runs/vfast_${SCENE}_s${SEED}_$(date +%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
PATCH_FILE="$RUN_DIR/ctrl.patch.yml"
SESS_ID="vfast_${SCENE}_s${SEED}_$(date +%H%M%S)"

cat > "$PATCH_FILE" <<YAML
- id: llm-pi-ai
  config:
    providers:
      dsfwd:
        api: openai-completions
        baseURL: "http://127.0.0.1:18590/v1"
        apiKeyEnv: PROBE_FORWARD_TOKEN
        compat: {thinkingFormat: deepseek, supportsDeveloperRole: false}
        retryPolicy: {mode: normal, maxRetries: 2}
        requestImagePixelBudget: 786432
        models:
          - {id: "deepseek-flash", name: "deepseek-flash", contextWindow: 1048576, maxTokens: 65536, input: [text, image], reasoningEfforts: {low: low, medium: medium, high: high}}
- id: agent-default-model
  config: {provider: dsfwd, model: "deepseek-flash", reasoningEffort: low}
YAML

PROMPT="FAST GENERAL PURE-VISION CLOSED-LOOP DSH ROBOT CONTROL (ZERO OBJECT GT XPOS, WITH NPU 3 SAM3!):
1. NEVER read any model.xml or any file outside ${RUN_DIR}. Talk ONLY to http://127.0.0.1:${PORT} using /data/home/g00826954/miniconda3/envs/ta_sam3/bin/python.
2. Step 1: Call POST /reset with {\"session_id\": \"${SESS_ID}\", \"scene\": \"${SCENE}\", \"out_dir\": \"${RUN_DIR}\", \"seed\": ${SEED}}, then read_image on step_00_init_main.png once to see the scene and task.
3. Step 2: You have NPU 3 SAM 3 zero-shot segmentation at POST http://127.0.0.1:${PORT}/segment_sam3 with {\"image_path\": \"<png>\", \"prompts\": [\"<target>\", \"<goal>\"]}! Call it on step_00_init_main.png (and optionally on wrist_cam images) to detect the target object and goal container purely from RGB pixels! You may combine SAM 3 centroids with OpenCV refinement on the cropped wrist_cam.
4. Step 3: Write ONE concise Python script ${RUN_DIR}/visual_servo_ctrl.py and run it to execute the entire closed-loop task in < 2 minutes:
   - Project main_cam detected pixel (u,v) of target object (and goal container if not specified as coordinates in task) onto table_z using camera_calib.
   - Move TCP to hover (table_z + 0.16..0.22 m, inside workspace_bounds) above target XY via POST /move_tcp.
   - Run 2 iterations of eye-in-hand wrist_cam visual servoing (320x320, center=(160,160), +u -> +X_world, -v -> +Y_world, scale = wrist_calib['m_per_px_at_table']) using SAM 3 / OpenCV centroid until |err| < 4 mm!
   - Descend to appropriate grasp height above table_z (e.g., +0.015 m for blocks/adapters/cups, +0.055 m for tall mustard bottle, +0.025 m for orange), POST /set_gripper {\"state\": \"close\"}, lift cleanly high enough to clear rims/sink walls (e.g., +0.20..0.42 m above table_z, staying within workspace_bounds!).
   - Move to hover above goal location (using SAM 3 + wrist_cam servoing if goal is a visible container like purple mat / black pan / blue cup, or using the task's target counter/table spot), lower gently, POST /set_gripper {\"state\": \"open\"}, retract upward.
   - Call POST /evaluate and print the exact JSON result!
5. Run visual_servo_ctrl.py once (if pass=false, you may inspect the rendered step images once, fix grasp/hover height or SAM3 prompt, reset and retry once!), then report the final /evaluate JSON."

cd "$RUN_DIR"
echo "[FAST VISION CTRL LAUNCH] $SCENE seed=$SEED -> $RUN_DIR"
printf "%s\n" "$PROMPT" | "$DSH_BIN" --profile headless --patch "$PATCH_FILE" --json - \
  >"$RUN_DIR/events.jsonl" 2>"$RUN_DIR/dsh_stderr.txt"
echo "[FAST VISION CTRL DONE] $RUN_DIR"
