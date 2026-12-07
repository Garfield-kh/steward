"""Run a macro robot port so that the original Steward Ego can drive it.

The original Ego commands a fixed-root generated body in planar terms (``lift``, ``reach``, ``wrist_yaw``,
``wrist_roll``, ``wrist_pitch`` and a heading-only ``base``), the same protocol the RoboCasa and SimplerEnv adapters
translate. This wrapper adds that translation on top of the port's own TCP-pose command and reports the planar
values next to the real joint encoders. It also sends the port's evaluator record, one JSON line per change, to
``$STEWARD_EVAL_FD`` (``success_ever`` = the port's own ``success``). The port, its benchmark settings and its
success check are unchanged.

usage: planar_bridge.py <port module> <port args...>   (e.g. planar_bridge.py calvin_port --jobs ... --job ...)
"""
import importlib
import json
import math
import os
import sys

import numpy as np

name = sys.argv[1]
sys.argv = [name + ".py"] + sys.argv[2:]
mod = importlib.import_module(name)
lb = sys.modules.get("libero_port", mod)

with open(os.environ["STEWARD_PROFILE_PATH"]) as f:
    PROFILE = json.load(f)
if not PROFILE["base"].get("fixedRoot"):
    raise SystemExit("planar_bridge: fixed-root profiles only")
_ARM = PROFILE["arms"][0]
TOOL_OFFSET = float(_ARM.get("tool_offset") or 0.0)
PIVOT = (float(PROFILE["base"]["pivot"][0]), float(PROFILE["base"]["pivot"][1]))
LATERAL = float(_ARM.get("lateral") or 0.0)
PLANAR = ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch")
BASE_TRANSLATION_TOL = 0.02  # m: a base command that translates more than this is refused (the root is fixed)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _tool_down(R):
    """The TCP orientation nearest to R whose approach axis (the TCP axis closest to straight down) points exactly
    down: the zero of the planar wrist angles."""
    down = np.array([0.0, 0.0, -1.0])
    k = int(np.argmax(np.abs(R.T @ down)))
    s = 1.0 if (R[:, k] @ down) > 0 else -1.0
    j = (k + 1) % 3
    u = R[:, j].copy()
    u[2] = 0.0
    u /= np.linalg.norm(u)
    cols = [None, None, None]
    cols[k] = s * down
    cols[j] = u
    i = 3 - k - j
    cols[i] = np.cross(cols[(i + 1) % 3], cols[(i + 2) % 3])
    return np.stack(cols, axis=1)


def _state(self):
    st = getattr(self, "_planar", None)
    if st is None:
        T = self.tcp_root()
        st = {"heading": 0.0, "tool_down": _tool_down(T[:3, :3]), "arm_cmd": {}}
        self._planar = st
    return st


def virtual_joints(self):
    st = _state(self)
    T = self.tcp_root()
    Rp = _rz(st["heading"])
    p0 = np.array([PIVOT[0], PIVOT[1], 0.0])
    p = Rp.T @ (T[:3, 3] - p0)
    Rt = Rp.T @ T[:3, :3] @ st["tool_down"].T
    return {"lift": float(T[2, 3]), "reach": float(p[0] - TOOL_OFFSET),
            "wrist_yaw": float(math.atan2(Rt[1, 0], Rt[0, 0])), "wrist_roll": float(math.atan2(Rt[2, 1], Rt[2, 2])),
            "wrist_pitch": float(math.asin(max(-1.0, min(1.0, Rt[2, 0]))))}


def _goal(self, v):
    st = _state(self)
    Rp = _rz(st["heading"])
    p = np.array([PIVOT[0], PIVOT[1], 0.0]) + Rp @ np.array([TOOL_OFFSET + v["reach"], LATERAL, 0.0])
    p[2] = v["lift"]
    T = np.eye(4)
    T[:3, :3] = Rp @ _rz(v["wrist_yaw"]) @ _ry(-v["wrist_pitch"]) @ _rx(v["wrist_roll"]) @ st["tool_down"]
    T[:3, 3] = p
    return T


def wrap_command(cls):
    orig = cls.__dict__["command"]

    def command(self, cmd):
        joints = dict(cmd.get("joints") or {})
        unknown = sorted(set(cmd) - {*PLANAR, "joints", "gripper", "base", "tcp"}) + sorted(set(joints) - set(PLANAR))
        if unknown:
            raise lb.Unsupported(f"not translatable to the benchmark's action (fixed-root arm, TCP pose + gripper): "
                                 f"{unknown}")
        st = _state(self)
        out = {k: cmd[k] for k in ("gripper", "tcp") if k in cmd}
        turn = False
        if "base" in cmd:
            bx, by, byaw = (float(x) for x in cmd["base"])
            if math.hypot(bx, by) > BASE_TRANSLATION_TOL:
                raise lb.Unsupported(f"the root is fixed: a base translation of ({bx:.3f}, {by:.3f}) m is not "
                                     f"translatable; only the heading of the arm's plane turns")
            st["heading"] = (byaw + math.pi) % (2 * math.pi) - math.pi
            turn = True
        planar = {k: float(cmd[k]) for k in PLANAR if k in cmd}
        planar.update({k: float(x) for k, x in joints.items()})
        if planar or turn:
            v = {**virtual_joints(self), **st["arm_cmd"], **planar}
            st["arm_cmd"] = {k: v[k] for k in PLANAR}
            out["tcp"] = _goal(self, st["arm_cmd"]).tolist()
        if "tcp" in out:
            new = np.asarray(out["tcp"], float).reshape(4, 4)
            old = st.get("goal_T")
            if old is None or np.linalg.norm(new[:3, 3] - old[:3, 3]) > 0.002 or np.abs(new[:3, :3] - old[:3, :3]).max() > 0.02:
                st["hist"] = []  # a new goal: the arm gets STALL_STEPS fresh steps before it can count as stopped
            st["goal_T"] = new
        if "gripper" in out:
            g = out["gripper"]
            closed = (next(iter(g.values())) if isinstance(g, dict) else g) == "close"
            if closed != st.get("closed"):
                st["closed"], st["grip_steps"] = closed, 0
        r = orig(self, out)
        if isinstance(r, dict) and "t" in r:
            r["t"] = float(r["t"]) + st.get("toff", 0.0)
        return r
    cls.command = command


def wrap_joints(cls):
    orig = cls.__dict__["joints"]

    def joints(self):
        out = orig(self)
        out.update(virtual_joints(self))
        return out
    cls.joints = joints


def wrap_proprio(cls):
    orig = cls.__dict__["proprioception"]

    def proprioception(self):
        r = orig(self)
        r["joints"] = self.joints()
        if "stamp" in r:
            r["stamp"] = float(r["stamp"]) + _state(self).get("toff", 0.0)
        r["odometry"] = {"x": 0.0, "y": 0.0, "yaw": float(_state(self)["heading"]), "sigma": {"pos": 0.0, "yaw": 0.0}}
        return r
    cls.proprioception = proprioception


# ---- clock: the benchmark advances only while the robot acts --------------------------------------------------
# Every env.step still counts against the official horizon. While the robot stands still (arm at its commanded pose
# or no longer moving, gripper settled) a clock wait does not step the benchmark: the world is frozen and only
# Steward's clock moves (an offset added to every time stamp the port reports). Thinking and observing therefore
# cost no benchmark steps, the way a policy's inference time costs none in the official evaluators.
ARM_AT_GOAL_M, ARM_AT_GOAL_RAD = 0.005, 0.03
STALL_STEPS, STALL_M = 20, 0.0003  # stopped: the distance to the goal shrank by less than STALL_M over STALL_STEPS steps
GRIP_STEPS = 15  # steps a gripper change is given to settle


def _moving(self):
    st = _state(self)
    if st.get("grip_steps", GRIP_STEPS) < GRIP_STEPS:
        return True
    goal = st.get("goal_T")
    if goal is None:
        return False
    T = self.tcp_root()
    dp = float(np.linalg.norm(T[:3, 3] - goal[:3, 3]))
    dR = T[:3, :3].T @ goal[:3, :3]
    da = float(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1.0) / 2.0))))
    if dp < ARM_AT_GOAL_M and da < ARM_AT_GOAL_RAD:
        return False
    hist = st.setdefault("hist", [])  # distance to the goal after each stepped step since the goal was set
    return len(hist) < STALL_STEPS or hist[-STALL_STEPS] - hist[-1] >= STALL_M  # still closing in on the goal


def wrap_wait(cls):
    orig = cls.__dict__["wait_until"]

    def wait_until(self, until, seconds, wall_timeout):
        st = _state(self)
        toff = st.setdefault("toff", 0.0)
        now = orig(self, None, 0.0, wall_timeout) + toff
        target = (now if until is None else float(until)) + float(seconds)
        while now < target - 1e-9:
            if not _moving(self):
                st["toff"] = toff = toff + (target - now)
                return target
            sim = orig(self, None, 1e-6, wall_timeout)  # exactly one official step
            st["grip_steps"] = st.get("grip_steps", GRIP_STEPS) + 1
            goal = st.get("goal_T")
            if goal is not None:
                st.setdefault("hist", []).append(float(np.linalg.norm(self.tcp_root()[:3, 3] - goal[:3, 3])))
                del st["hist"][:-STALL_STEPS]
            now = sim + toff
        return now
    cls.wait_until = wait_until


def wrap_kin(cls):
    orig = cls.__dict__["kinematics"]

    def kinematics(self):
        r = orig(self)
        if "stamp" in r:
            r["stamp"] = float(r["stamp"]) + _state(self).get("toff", 0.0)
        r["joint_encoders"] = self.joints()
        return r
    cls.kinematics = kinematics


fd = os.environ.get("STEWARD_EVAL_FD")
pipe = os.fdopen(int(fd), "w", buffering=1) if fd else None
last = [None]


def wrap_dump(cls):
    orig = cls.__dict__["_dump"]

    def _dump(self):
        orig(self)
        if pipe is None:
            return
        try:
            with open(os.path.join(self.out, "eval.json")) as f:
                rec = json.load(f)
            line = {k: rec.get(k) for k in ("lang", "steps", "horizon_steps", "success_now", "success_step", "task")}
            line["success_ever"] = bool(rec.get("success"))
            key = json.dumps(line, sort_keys=True)
            if key != last[0]:
                last[0] = key
                pipe.write(key + "\n")
        except (OSError, ValueError):
            pass
    cls._dump = _dump


for m in {id(mod): mod, id(lb): lb}.values():
    for obj in list(vars(m).values()):
        if isinstance(obj, type) and hasattr(obj, "tcp_root"):
            for meth, wrap in (("command", wrap_command), ("joints", wrap_joints), ("kinematics", wrap_kin),
                               ("proprioception", wrap_proprio), ("_dump", wrap_dump), ("wait_until", wrap_wait)):
                if meth in obj.__dict__:
                    wrap(obj)
mod.main()
