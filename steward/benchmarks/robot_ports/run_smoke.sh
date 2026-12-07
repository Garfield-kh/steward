#!/usr/bin/env bash
# Brain-free smoke test of one robot port (CALVIN, LIBERO, VLABench, ManiSkill2 or MetaWorld) behind the planar
# bridge: start the port on one official episode, read /identity, /sensors and /sensors/kinematics, fetch one RGB-D
# frame per camera, send one planar arm command (lift +0.05 m), advance the clock, check that the arm rose, check that
# a base translation gets HTTP 400, and read the evaluator record. No Steward, no model, no network beyond 127.0.0.1.
#
# usage: run_smoke.sh BENCH [port args...]
#   BENCH: calvin | libero | vlabench | maniskill2 | metaworld; port args as the port's own --help, for example
#     run_smoke.sh calvin --jobs jobs.json --job lift_red_block_table__r00
#     run_smoke.sh libero --suite libero_spatial --task-id 0 --init 0
#     run_smoke.sh vlabench --track track_1_in_distribution --task select_toy --episode 0
#     run_smoke.sh maniskill2 --env LiftCube-v0 --seed 0
#     run_smoke.sh metaworld --task bin-picking-v3 --variant 0
# Environment (defaults in brackets): PYTHON [python3] (a command; may include a wrapper)  PORT [20951]  OUT [./smoke_out_BENCH]
#   STEWARD_PROFILE_PATH [the body's profile in steward/embodiments/generated]  plus what the port needs (setup.md)
# Exit code 0 = pass. Results: $OUT/smoke.json, port log $OUT/port.log.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=$1; shift
case $BENCH in
  calvin) BODY=calvin-panda;; libero) BODY=${STEWARD_BODY:-libero-mounted-panda};; vlabench) BODY=vlabench-franka;;
  maniskill2) BODY=maniskill2-panda;; metaworld) BODY=metaworld-sawyer;;
  *) echo "unknown benchmark $BENCH"; exit 2;;
esac
PYTHON=${PYTHON:-python3}; PORT=${PORT:-20951}; OUT=${OUT:-$PWD/smoke_out_$BENCH}
export STEWARD_BODY=$BODY
export STEWARD_PROFILE_PATH=${STEWARD_PROFILE_PATH:-$HERE/../../embodiments/generated/$BODY.yaml}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$OUT"
(cd "$HERE" && exec $PYTHON -u planar_bridge.py "${BENCH}_port" "$@" --port "$PORT" --out "$OUT") > "$OUT/port.log" 2>&1 0<&- &
PID=$!
cleanup() { if kill -0 "$PID" 2>&-; then kill "$PID"; fi; }
trap cleanup EXIT
for _ in $(seq 1 900); do
  grep -q "robot port up" "$OUT/port.log" && break
  kill -0 "$PID" 2>&- || { echo "port exited during start"; tail -20 "$OUT/port.log"; exit 1; }
  sleep 1
done
grep -q "robot port up" "$OUT/port.log" || { echo "port did not start in 15 min"; exit 1; }
$PYTHON - "$PORT" "$OUT" "$BODY" <<'EOF'
import io, json, sys, urllib.error, urllib.request
import numpy as np

port, out, body = int(sys.argv[1]), sys.argv[2], sys.argv[3]
base = f"http://127.0.0.1:{port}"


def get(path):
    with urllib.request.urlopen(base + path, timeout=600) as r:
        return r.read()


def post(path, obj):
    req = urllib.request.Request(base + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


res, ok = {}, True
ident = json.loads(get("/identity"))
res["identity_ok"] = ident.get("embodiment") == body
sens = json.loads(get("/sensors"))
cams = [c["id"] for c in sens["cameras"]]
res["cameras"] = cams
kin = json.loads(get("/sensors/kinematics"))
enc = kin["joint_encoders"]
res["planar_encoders_ok"] = all(k in enc for k in ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch"))
frames = {}
for c in cams:
    z = np.load(io.BytesIO(get(f"/sensors/rgbd?camera={c}")))
    rgb, depth = z["rgb"], z["depth"]
    frames[c] = {"shape": list(rgb.shape), "rgb_std": float(rgb.std()), "depth_valid": float((depth > 0).mean())}
res["frames"] = frames
res["frames_ok"] = all(f["rgb_std"] > 1.0 and f["depth_valid"] > 0.1 for f in frames.values())
lift0 = float(enc["lift"])
code, _ = post("/command", {"lift": lift0 + 0.05})
res["command_status"] = code
code, w = post("/clock/wait", {"seconds": 3.0, "timeoutS": 600})
lift1 = float(json.loads(get("/sensors/kinematics"))["joint_encoders"]["lift"])
res["lift_before_after"] = [round(lift0, 4), round(lift1, 4)]
res["arm_moved_ok"] = lift1 - lift0 > 0.02
code, err = post("/command", {"base": [0.5, 0.0, 0.0]})
res["base_translation_refused_ok"] = code == 400
try:
    ev = json.load(open(f"{out}/eval.json"))
    res["eval"] = {k: ev.get(k) for k in ("lang", "steps", "horizon_steps", "success")}
    res["eval_ok"] = bool(ev.get("lang")) and "success" in ev
except (OSError, ValueError) as exc:
    res["eval_ok"], res["eval_error"] = False, repr(exc)
ok = all(v for k, v in res.items() if k.endswith("_ok"))
res["pass"] = ok
json.dump(res, open(f"{out}/smoke.json", "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)
EOF
