"""ManiSkill3 robot port: one ManiSkill3 (SAPIEN 3) task episode behind Steward's HTTP robot port.

The episode is ManiSkill3's own environment
(``gym.make(env_id, obs_mode="rgbd", control_mode="pd_ee_delta_pose", num_envs=1)``), ``reset(seed=SEED)``, then at
most ``max_episode_steps`` official ``env.step`` calls at the env's control frequency (20 Hz). Success:
``info["success"]`` of every step (ManiSkill3's ``evaluate()``), on the evaluator channel only (``<out>/eval.json``
and ``$STEWARD_EVAL_FD``).

Supports both fixed-base ``panda`` (``maniskill3-panda``, 7-D action, default ``base_camera``; 100% backward-compatible
standalone or under ``planar_bridge.py``) and mobile-base ``fetch`` (``maniskill3-fetch``, 12-D action: 6-D EE delta in
``torso_lift_link`` frame + gripper + 3-D body ``[head_pan, head_tilt, torso_lift]`` + 2-D ``PDBaseForwardVelController``,
default ``fetch_head,fetch_hand``). Use ``--robot`` or ``MS3_ROBOT_UID`` (default ``auto`` from ``env.agent.uid``).

Robot routes: as ``libero_port.serve``.
  panda   ``/command`` {"tcp": 4x4 TCP pose in ``panda_link0``} and/or {"gripper": open|close}.
  fetch   ``/command`` accepts planar (``lift``, ``reach``, ``wrist_yaw``, ``wrist_roll``, ``wrist_pitch``),
          ``joints``, ``base`` (``[x, y, yaw]``), ``tcp`` (in ``base_link``), and ``gripper`` directly; reports live
          ``odometry`` from ``base_link.pose``, virtual + real ``joints``, and ``gripper.holding`` via settled
          finger encoders (no ``planar_bridge.py`` needed).

Cameras (``MS3_CAMERAS``, default ``base_camera`` for panda / ``fetch_head,fetch_hand`` for fetch): the env's own
sensor cameras at ``MS3_IMG`` square (default 128, ManiSkill3's official size; 0 keeps the task default), RGB plus
depth (``obs["sensor_data"][cam]``, int16 mm converted to metres), poses and intrinsics from
``obs["sensor_param"][cam]`` (``extrinsic_cv``, ``intrinsic_cv``).

Rendering (``STEWARD_BENCH_RENDERER``, default ``native``):
  native          ManiSkill3's own SAPIEN 3 renderer (Vulkan GPU or Mesa lavapipe on CPU/NPU hosts)
  npu_tex         Ascend NPU T2 textured clay via ``sapien3_renderer.py``
  tex_lit         Ascend NPU T3 lit PBR deferred shader (aliases: ``t3``, ``torch_render``)
  module:factory  custom renderer plugin ``factory(env, cameras)`` returning ``.render(cam) -> (rgb, depth)``

Usage: python maniskill3_port.py --env PickCube-v1 [--robot fetch|panda] --seed 0 --port 21831 --out RUN
"""
from __future__ import annotations

import argparse
import atexit
import importlib
import inspect
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402

DEFAULT_BODIES = {"panda": "maniskill3-panda", "fetch": "maniskill3-fetch"}
DEFAULT_CAMERAS = {"panda": ("base_camera",), "fetch": ("fetch_head", "fetch_hand")}
BODY = os.environ.get("STEWARD_BODY", "maniskill3-panda")
CAMERAS = tuple(c for c in os.environ.get("MS3_CAMERAS", "base_camera").split(",") if c)
IMG = int(os.environ.get("MS3_IMG", "128"))
PLANAR = ("lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch")
FETCH_TOOL_OFFSET = 0.0326
FETCH_LATERAL = 0.0
FETCH_TOOL_DOWN = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=float)
GRIP_SETTLE_STEPS = 20
FINGER_SETTLE_M = 0.0005
FINGER_HOLD_GAP_M = 0.004
ARM_AT_TARGET_M, ARM_AT_TARGET_RAD = 0.004, 0.025
BASE_AT_TARGET_M, BASE_AT_TARGET_RAD = 0.015, 0.018
STALL_WINDOW = 12
# ManiSkill3 names no task text; the port states each task's goal (its success check) as the instruction
TASK_TEXT = {
    "PickCube-v1": "pick up the red cube and move it to the green sphere",
    "PushCube-v1": "push the cube onto the red-and-white target",
    "StackCube-v1": "pick up the red cube and stack it on the green cube",
    "LiftPegUpright-v1": "lift the peg and stand it upright on the table",
    "PokeCube-v1": "poke the red cube with the peg onto the red-and-white target",
    "PullCube-v1": "pull the cube onto the red-and-white target",
    "PegInsertionSide-v1": "pick up the peg and insert it into the hole in the box",
    "PlaceSphere-v1": "pick up the sphere and place it in the bin",
}


def _parse_renderer_spec(raw: str | None = None) -> tuple[str, str]:
    """Return ``(canonical_mode, raw_spec)``. Lazily uses ``renderer_factory`` if present."""
    spec = (raw if raw is not None else os.environ.get("STEWARD_BENCH_RENDERER", "native")).strip() or "native"
    try:
        from renderer_factory import parse_renderer  # type: ignore[import-not-found]
        parsed = parse_renderer(spec)
        if isinstance(parsed, tuple) and len(parsed) == 2:
            kind, canon = parsed
            return ("tex_lit" if kind == "torch_render" else kind), canon
    except Exception:
        pass
    low = spec.lower()
    if low == "native":
        return "native", "native"
    if low in ("npu_tex", "t2", "npu"):
        return "npu_tex", spec
    if low in ("tex_lit", "t3", "lit", "torch_render"):
        return "tex_lit", spec
    if ":" in spec:
        return "plugin", spec
    raise SystemExit(
        f"STEWARD_BENCH_RENDERER={spec!r}: expected native, npu_tex, tex_lit, torch_render, or module:factory"
    )


def _load_plugin(spec: str, env, cameras: dict):
    mod_name, fn_name = spec.split(":", 1)
    fn = getattr(importlib.import_module(mod_name), fn_name)
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values()
              if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    return fn(env, cameras) if len(params) >= 2 else fn(env)


def _ms3_hidden_ids(u) -> set[int]:
    hidden = set()
    for ob in getattr(u, "_hidden_objects", []) or []:
        for o in getattr(ob, "_objs", []):
            try:
                hidden.add(int(o.entity.per_scene_id) if hasattr(o, "entity") else int(o.per_scene_id))
            except Exception:
                pass
    return hidden


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _scalar(v):
    a = _np(v)
    if a.size != 1:
        return None
    x = a.reshape(-1)[0]
    return bool(x) if isinstance(x, (bool, np.bool_)) else float(x)


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _wrap_pi(a: float) -> float:
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def _euler_xyz(R: np.ndarray) -> np.ndarray:
    """Intrinsic XYZ Euler angles (Rx(a) @ Ry(b) @ Rz(c)) matching ManiSkill3 PDEEPoseController."""
    ry = math.asin(max(-1.0, min(1.0, float(R[0, 2]))))
    rx = math.atan2(float(-R[1, 2]), float(R[2, 2]))
    rz = math.atan2(float(-R[0, 1]), float(R[0, 0]))
    return np.array([rx, ry, rz], dtype=float)


class EvalSink:
    """Evaluator channel: writes ``<out>/eval.json`` and streams updates to ``$STEWARD_EVAL_FD`` when unbridged."""

    def __init__(self, out: str, *, bridged: bool = False):
        self.out = out
        fd = None if bridged else os.environ.get("STEWARD_EVAL_FD")
        self.f = os.fdopen(int(fd), "w", buffering=1) if fd else None
        self._last: str | None = None

    def write(self, rec: dict) -> None:
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))
        if self.f is not None:
            line = {
                "env": rec.get("env"),
                "task": rec.get("task", rec.get("env")),
                "seed": rec.get("seed"),
                "lang": rec.get("lang"),
                "steps": rec.get("steps"),
                "horizon_steps": rec.get("horizon_steps"),
                "success_now": rec.get("success_now"),
                "success_step": rec.get("success_step"),
                "success": bool(rec.get("success")),
                "success_ever": bool(rec.get("success")),
            }
            key = json.dumps(line, sort_keys=True)
            if key != self._last:
                self._last = key
                try:
                    self.f.write(key + "\n")
                except OSError:
                    pass

    def close(self) -> None:
        if self.f is not None:
            try:
                self.f.flush()
                self.f.close()
            except OSError:
                pass
            self.f = None


class ManiSkill3Port(lb.LiberoPort):
    def __init__(self, env_id: str, seed: int, out: str, frame_dt: float, robot: str | None = None):  # noqa: D107
        import gymnasium as gym
        import sapien
        import mani_skill.envs  # noqa: F401  (registers the envs)
        from mani_skill.envs.utils.system import backend
        from mani_skill.utils.registration import REGISTERED_ENVS

        self.out, self.frame_dt = out, frame_dt
        os.makedirs(out, exist_ok=True)
        self.env_id, self.seed = env_id, seed
        self.instruction = os.environ.get("MS3_LANG") or TASK_TEXT.get(env_id, "")
        orig_parse = backend.parse_backend_device_id
        backend.parse_backend_device_id = (
            lambda val: (val, None) if isinstance(val, str) and val.startswith("pci:") else orig_parse(val)
        )
        req_robot = (robot if robot is not None else os.environ.get("MS3_ROBOT_UID", "")).strip().lower()
        if req_robot not in ("", "auto", "panda", "fetch"):
            raise SystemExit(f"unsupported --robot / MS3_ROBOT_UID {req_robot!r}; expected 'panda', 'fetch', or 'auto'")
        sim_backend = os.environ.get("MS3_SIM_BACKEND", "cpu")
        render_backend = os.environ.get("MS3_RENDER_BACKEND") or str(sapien.render.RenderSystem().device)
        kw = {
            "obs_mode": "rgbd",
            "control_mode": "pd_ee_delta_pose",
            "num_envs": 1,
            "sim_backend": sim_backend,
            "render_backend": render_backend,
        }
        if req_robot in ("panda", "fetch"):
            kw["robot_uids"] = req_robot
        if IMG > 0:
            kw["sensor_configs"] = {"width": IMG, "height": IMG}
        self.env = gym.make(env_id, **kw)
        self.obs, _ = self.env.reset(seed=seed)
        self.u = self.env.unwrapped
        self.robot_uid = str(getattr(self.u.agent, "uid", "panda")).lower()
        if self.robot_uid not in DEFAULT_BODIES:
            raise SystemExit(f"unsupported ManiSkill3 agent.uid {self.robot_uid!r}; expected one of {tuple(DEFAULT_BODIES)}")
        self.is_fetch = self.robot_uid == "fetch"
        self.body = os.environ.get("STEWARD_BODY", "").strip() or DEFAULT_BODIES[self.robot_uid]
        env_cams = tuple(c.strip() for c in os.environ.get("MS3_CAMERAS", "").split(",") if c.strip())
        req_cams = env_cams or DEFAULT_CAMERAS[self.robot_uid]

        spec_steps = self.env.spec.max_episode_steps if self.env.spec is not None else None
        if spec_steps is None:
            spec_steps = gym.spec(env_id).max_episode_steps
        if spec_steps is None and env_id in REGISTERED_ENVS:
            spec_steps = REGISTERED_ENVS[env_id].max_episode_steps
        self.max_steps = int(spec_steps)
        self.episode = f"maniskill3-{env_id}-s{seed}"
        sensor_data = self.obs["sensor_data"]
        missing = [c for c in req_cams if c not in sensor_data]
        if missing:
            raise SystemExit(f"requested cameras {missing} absent from {env_id}; available: {list(sensor_data)}")
        self.cameras = {}
        for c in req_cams:
            rgb = _np(sensor_data[c]["rgb"])
            if rgb.ndim == 4:
                rgb = rgb[0]
            self.cameras[c] = (int(rgb.shape[1]), int(rgb.shape[0]))
        self.robot = self.u.agent.robot
        self.tcp = self.u.agent.tcp
        self.links_map = {l.name: l for l in self.robot.get_links()}
        self.root_link = self.links_map["base_link" if self.is_fetch else "panda_link0"]
        self.all_joint_names = [j.name for j in self.robot.get_active_joints()]
        self.qidx = {n: i for i, n in enumerate(self.all_joint_names)}
        self.qlim = {
            j.name: tuple(float(x) for x in _np(j.get_limits()).reshape(-1)[:2])
            for j in self.robot.get_active_joints()
        }
        self.cc = self.u.agent.controller
        self.action_mapping = dict(getattr(self.cc, "action_mapping", None) or getattr(self.cc, "_action_mapping"))
        self.action_dim = int(self.env.action_space.shape[-1])
        arm_ctrl = self.cc.controllers["arm"]
        cfg = arm_ctrl.config
        arm_root_name = str(getattr(cfg, "root_link_name", "") or self.root_link.name)
        self.arm_root_link = self.links_map[arm_root_name]
        self.arm_names = [j.name for j in arm_ctrl.joints] if self.is_fetch else [f"panda_joint{i}" for i in range(1, 8)]
        grip_ctrl = self.cc.controllers["gripper"]
        self.finger_names = (
            [j.name for j in grip_ctrl.joints] if self.is_fetch else ["panda_finger_joint1", "panda_finger_joint2"]
        )
        self.pos_bound = float(np.asarray(cfg.pos_upper, float).reshape(-1)[0])
        self.rot_bound = float(np.asarray(cfg.rot_upper, float).reshape(-1)[0])
        # ManiSkill3 PDEEPoseController._clip_and_scale_action multiplies rot_action by cfg.rot_lower (negative).
        self.rot_scale = float(np.asarray(cfg.rot_lower, float).reshape(-1)[0])
        self.ctrl_frame = str(cfg.frame)

        self.tool_offset = FETCH_TOOL_OFFSET
        self.lateral = FETCH_LATERAL
        self.tool_down = FETCH_TOOL_DOWN
        self.body_names: list[str] = []
        self.body_bound = 0.1
        self.base_joint_names: list[str] = []
        self.base_v_max, self.base_w_max = 1.0, 3.14
        self.torso_name: str | None = None
        self.torso_goal = 0.0
        self.torso_explicit = False
        self.head_goal = [0.0, 0.0]
        self.shoulder_zero_z = 0.786
        self._pm = None
        if self.is_fetch:
            body_ctrl = self.cc.controllers["body"]
            self.body_names = [j.name for j in body_ctrl.joints]
            self.body_bound = float(np.asarray(body_ctrl.config.upper, float).reshape(-1)[0])
            base_ctrl = self.cc.controllers["base"]
            self.base_joint_names = [j.name for j in base_ctrl.joints]
            b_up = np.asarray(base_ctrl.config.upper, float).reshape(-1)
            self.base_v_max, self.base_w_max = float(b_up[0]), float(b_up[1])
            self.torso_name = "torso_lift_joint"
            self.torso_goal = self._q(self.torso_name)
            p_r, R_r = self._root()
            p_sh, _ = self._mat(self.links_map["shoulder_lift_link"].pose)
            self.shoulder_zero_z = float((R_r.T @ (p_sh - p_r))[2]) - self.torso_goal

        self.arm_goal = None
        self.base_goal = None
        self._base_arrived_xy = False
        self._base_turning = False
        self._arm_stall_hist: list[tuple[float, float]] = []
        self._base_stall_hist: list[tuple[float, float]] = []
        self._torso_stall_hist: list[float] = []
        self._arm_stalled = False
        self._base_stalled = False
        self._torso_stalled = False
        self.closed = None
        self.grip_steps = GRIP_SETTLE_STEPS
        self.gap_prev = self._gap()
        self.telemetry_frames = 0
        self.steps = 0
        self.t = 0.0
        self._toff = 0.0
        self.success_now, self.success_step = False, None
        self.last_info = {}
        self.n_frames, self.next_frame = 0, 0.0
        self.renderer = None
        self.renderer_mode, self.renderer_spec = _parse_renderer_spec()
        self.renderer_label = (
            "native_sapien3" if self.renderer_mode == "native"
            else (self.renderer_spec if self.renderer_mode == "plugin" else self.renderer_mode)
        )
        self._ext_renderer = None
        self._s3_renderer = None
        if self.renderer_mode in ("npu_tex", "tex_lit"):
            from sapien3_renderer import Sapien3Renderer

            first_cam = next(iter(self.cameras))
            fw, fh = self.cameras[first_cam]
            K0 = _np(self.obs["sensor_param"][first_cam]["intrinsic_cv"]).astype(np.float64)
            if K0.ndim == 3:
                K0 = K0[0]
            near = float(getattr(self.u._sensors[first_cam].camera, "near", 0.01))
            self._s3_renderer = Sapien3Renderer(
                self.u.scene.sub_scenes[0],
                {"name": first_cam, "W": fw, "H": fh, "K_mat": K0, "Twc": self._cam_pose(first_cam), "near": near},
                mode=self.renderer_mode,
                hidden_ids=_ms3_hidden_ids(self.u),
                task="live",
                name=f"live_s{seed}",
            )
            atexit.register(self._close_renderer)
        elif self.renderer_mode == "plugin":
            self._ext_renderer = _load_plugin(self.renderer_spec, self.env, dict(self.cameras))
            atexit.register(self._close_renderer)
        self.sink = EvalSink(out, bridged=getattr(self.__class__, "_orig_wait_until", None) is not None)
        atexit.register(self.sink.close)
        self._check_profile_cameras()
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    def _close_renderer(self) -> None:
        for obj in (self._s3_renderer, self._ext_renderer):
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
        self._s3_renderer = None
        self._ext_renderer = None

    def _check_profile_cameras(self) -> None:
        """Refuse an episode whose camera mount disagrees with ``$STEWARD_PROFILE_PATH`` by more than 1 mm."""
        path = os.environ.get("STEWARD_PROFILE_PATH")
        if not path:
            return
        with open(path) as f:
            prof = json.load(f)
        if prof.get("id") != self.body:
            raise SystemExit(f"{path}: id {prof.get('id')!r} != {self.body!r}")
        if self.is_fetch:
            arm0 = (prof.get("arms") or [{}])[0]
            if "tool_offset" in arm0:
                self.tool_offset = float(arm0["tool_offset"])
            if "lateral" in arm0:
                self.lateral = float(arm0["lateral"])
            td = ((arm0.get("tcp") or {}).get("tool_down"))
            if td is not None:
                self.tool_down = np.asarray(td, dtype=float)
        for cam in prof.get("cameras", []):
            cid = cam.get("id")
            host = cam.get("body")
            if cid not in self.cameras:
                continue
            if not self.is_fetch and host != "panda_link0":
                continue
            if host not in self.links_map:
                continue
            p0, R0 = self._mat(self.links_map[host].pose)
            T = self._cam_pose(cid)
            live = R0.T @ (T[:3, 3] - p0)
            gap = float(np.linalg.norm(live - np.asarray(cam["mount"]["p"], float)))
            if gap > 0.001:
                raise SystemExit(
                    f"camera {cid} in {self.env_id} is {gap * 1000:.1f} mm from profile {self.body}'s mount; "
                    f"this task needs its own camera profile"
                )

    # ---- state ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _mat(pose):
        T = _np(pose.to_transformation_matrix())
        if T.ndim == 3:
            T = T[0]
        return np.asarray(T[:3, 3], float), np.asarray(T[:3, :3], float)

    def _root(self):
        return self._mat(self.root_link.pose)

    def _q(self, name):
        return float(_np(self.robot.get_qpos()).reshape(-1)[self.qidx[name]])

    def _gap(self) -> float:
        return sum(abs(self._q(n)) for n in self.finger_names)

    def _sim_time(self) -> float:
        return self.t + self._toff if self.is_fetch else self.t

    def _odometry(self) -> dict:
        if not self.is_fetch:
            return {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}
        p, R = self._root()
        return {"x": float(p[0]), "y": float(p[1]), "yaw": float(math.atan2(R[1, 0], R[0, 0])),
                "sigma": {"pos": 0.0, "yaw": 0.0}}

    def virtual_joints(self) -> dict:
        T = self.tcp_root()
        Rt = T[:3, :3] @ self.tool_down.T
        return {
            "lift": float(T[2, 3]),
            "reach": float(T[0, 3] - self.tool_offset),
            "wrist_yaw": float(math.atan2(Rt[1, 0], Rt[0, 0])),
            "wrist_roll": float(math.atan2(Rt[2, 1], Rt[2, 2])),
            "wrist_pitch": float(math.asin(max(-1.0, min(1.0, float(Rt[2, 0]))))),
        }

    def joints(self) -> dict:
        if not self.is_fetch:
            return {n: self._q(n) for n in self.arm_names + self.finger_names}
        out = self.virtual_joints()
        for n in self.all_joint_names:
            out[n] = self._q(n)
        return out

    def gripper(self) -> dict:
        q = [self._q(n) for n in self.finger_names]
        state = None if self.closed is None else ("closed" if self.closed else "open")
        if not self.is_fetch:
            return {"state": state, "holding": None, "fingerQpos": q}
        gap = abs(q[0]) + abs(q[1])
        settled = self.grip_steps >= 3 and abs(gap - self.gap_prev) < FINGER_SETTLE_M
        return {"state": state, "holding": bool(self.closed and settled and gap > FINGER_HOLD_GAP_M), "fingerQpos": q}

    def tcp_world(self):
        return self._mat(self.tcp.pose)

    def identity(self) -> dict:
        return {"robotId": "robot-1", "embodiment": self.body}

    def proprioception(self) -> dict:
        g = self.gripper()
        return {"stamp": self._sim_time(), "episode": self.episode, "joints": self.joints(),
                "grippers": {"gripper": g}, "gripper": g, "odometry": self._odometry()}

    def _cam_pose(self, cam):
        E = _np(self.obs["sensor_param"][cam]["extrinsic_cv"]).astype(float)  # world -> camera (OpenCV axes)
        if E.ndim == 3:
            E = E[0]
        if E.shape == (3, 4):
            E = np.vstack([E, [0, 0, 0, 1]])
        return np.linalg.inv(E)

    def camera_fovy(self, cam: str) -> float:
        K = _np(self.obs["sensor_param"][cam]["intrinsic_cv"]).astype(float)
        if K.ndim == 3:
            K = K[0]
        h = self.cameras[cam][1]
        return float(np.degrees(2.0 * np.arctan(0.5 * h / K[1, 1])))

    def kinematics(self) -> dict:
        poses = {c: self._cam_pose(c) for c in self.cameras}
        ref = next(iter(self.cameras))
        inv = np.linalg.inv(poses[ref])
        return {"stamp": self._sim_time(), "reference_camera": ref, "calibration_source": "rig_calibration",
                "camera_axes": "opencv_x_right_y_down_z_forward", "joint_encoders": self.joints(),
                "views": {c: {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(), "width": w, "height": h}
                          for c, (w, h) in self.cameras.items()}}

    def image(self, cam: str):
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; port cameras: {list(self.cameras)}")
        if self._s3_renderer is not None:
            w, h = self.cameras[cam]
            K = _np(self.obs["sensor_param"][cam]["intrinsic_cv"]).astype(np.float64)
            if K.ndim == 3:
                K = K[0]
            near = float(getattr(self.u._sensors[cam].camera, "near", 0.01))
            views = {
                cam: {
                    "K": (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])),
                    "Twc": self._cam_pose(cam),
                    "H": h,
                    "W": w,
                    "near": near,
                }
            }
            rgb, depth = self._s3_renderer.render_views(views)[cam]
            return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), np.asarray(depth, dtype=np.float64)
        if self._ext_renderer is not None:
            out = self._ext_renderer.render(cam) if hasattr(self._ext_renderer, "render") else self._ext_renderer(cam)
            rgb = np.ascontiguousarray(out[0][..., :3], dtype=np.uint8)
            depth = np.asarray(out[1], dtype=np.float64)
            if depth.ndim == 3:
                depth = depth[..., 0]
            return rgb, depth
        img = self.obs["sensor_data"][cam]
        rgb = _np(img["rgb"])
        if rgb.ndim == 4:
            rgb = rgb[0]
        depth = _np(img["depth"])
        if depth.ndim == 4:
            depth = depth[0]
        if depth.ndim == 3:
            depth = depth[..., 0]
        # ManiSkill3's default/minimal shaders return depth as int16 in millimeters.
        depth_m = depth.astype(np.float64) / 1000.0 if np.issubdtype(depth.dtype, np.integer) else depth.astype(np.float64)
        return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), depth_m

    def rgbd(self, cam) -> bytes:
        return super().rgbd(cam or next(iter(self.cameras)))

    def camera_png(self, cam, width=None, height=None) -> bytes:
        return super().camera_png(cam or next(iter(self.cameras)), width, height)

    # ---- commands ------------------------------------------------------------------------------------------------
    def _fk_tcp_root(self, q_overrides: dict[str, float]) -> np.ndarray:
        """Forward kinematics of ``gripper_link`` in ``base_link`` frame for explicit arm-joint commands."""
        if self._pm is None:
            self._pm = self.robot._objs[0].create_pinocchio_model()
            lnames = [l.name for l in self.robot.get_links()]
            self._pm_base_idx = lnames.index(self.root_link.name)
            self._pm_tcp_idx = lnames.index(self.tcp.name)
        qv = _np(self.robot.get_qpos()).reshape(-1).astype(float).copy()
        for name, val in q_overrides.items():
            idx = self.qidx[name]
            lo, hi = self.qlim[name]
            if math.isfinite(lo) and math.isfinite(hi):
                val = min(max(float(val), lo), hi)
            qv[idx] = float(val)
        self._pm.compute_forward_kinematics(qv)
        Tb = _np(self._pm.get_link_pose(self._pm_base_idx).to_transformation_matrix())
        Tt = _np(self._pm.get_link_pose(self._pm_tcp_idx).to_transformation_matrix())
        return np.linalg.inv(Tb) @ Tt

    def _apply_fetch_joints(self, joints: dict) -> dict[str, float]:
        unknown = sorted(set(joints) - set(PLANAR) - set(self.qidx))
        if unknown:
            raise lb.Unsupported(f"unknown joint(s) for {self.body}: {unknown}")
        planar: dict[str, float] = {}
        arm_overrides: dict[str, float] = {}
        for name, raw in joints.items():
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise lb.Unsupported(f"non-numeric target for joint {name!r}: {raw!r}") from exc
            if not math.isfinite(val):
                raise lb.Unsupported(f"non-finite target for joint {name!r}: {val!r}")
            if name in PLANAR:
                planar[name] = val
            elif name in self.base_joint_names:
                raise lb.Unsupported(f"use {{'base': [x, y, yaw]}} instead of base joint {name!r}")
            elif name in self.finger_names:
                raise lb.Unsupported(f"use {{'gripper': 'open'|'close'}} instead of finger joint {name!r}")
            elif name == self.torso_name:
                lo, hi = self.qlim[name]
                self.torso_goal = min(max(val, lo), hi) if math.isfinite(lo) and math.isfinite(hi) else val
                self.torso_explicit = True
                self._torso_stall_hist.clear()
                self._torso_stalled = False
            elif name in ("head_pan_joint", "head_tilt_joint"):
                lo, hi = self.qlim[name]
                clamped = min(max(val, lo), hi) if math.isfinite(lo) and math.isfinite(hi) else val
                self.head_goal[0 if name == "head_pan_joint" else 1] = clamped
            else:
                arm_overrides[name] = val
        if arm_overrides:
            if self.torso_name is not None:
                arm_overrides.setdefault(self.torso_name, self.torso_goal)
            T = self._fk_tcp_root(arm_overrides)
            self.arm_goal = (T[:3, 3].copy(), T[:3, :3].copy())
            self._arm_stall_hist.clear()
            self._arm_stalled = False
        return planar

    def command(self, cmd: dict) -> dict:
        if not self.is_fetch:
            unknown = sorted(set(cmd) - {"tcp", "gripper"})
            if unknown:
                raise lb.Unsupported(f"not translatable to ManiSkill3's pd_ee_delta_pose action: {unknown}")
            if "tcp" in cmd:
                T = np.asarray(cmd["tcp"], dtype=float).reshape(4, 4)
                if not np.all(np.isfinite(T)):
                    raise lb.Unsupported("tcp: non-finite pose")
                self.arm_goal = (T[:3, 3].copy(), T[:3, :3].copy())
            if "gripper" in cmd:
                grip = cmd["gripper"]
                val = next(iter(grip.values())) if isinstance(grip, dict) else grip
                if val not in ("open", "close"):
                    raise lb.Unsupported(f"unsupported gripper command: {val!r}")
                self.closed = val == "close"
            return {"ok": True, "t": self._sim_time()}

        allowed = {*PLANAR, "joints", "base", "tcp", "gripper"}
        unknown = sorted(set(cmd) - allowed)
        if unknown:
            raise lb.Unsupported(f"not translatable to ManiSkill3 Fetch action: {unknown}")
        planar: dict[str, float] = {}
        for k in PLANAR:
            if k in cmd:
                val = float(cmd[k])
                if not math.isfinite(val):
                    raise lb.Unsupported(f"non-finite {k}: {cmd[k]!r}")
                planar[k] = val
        if "joints" in cmd:
            if not isinstance(cmd["joints"], dict):
                raise lb.Unsupported("joints must be a mapping")
            j_planar = self._apply_fetch_joints(cmd["joints"])
            planar.update(j_planar)
        if planar:
            if "tcp" in cmd:
                raise lb.Unsupported("cannot combine 'tcp' with planar joint targets")
            v = {**self.virtual_joints(), **planar}
            p = np.array([self.tool_offset + float(v["reach"]), self.lateral, float(v["lift"])], dtype=float)
            R = (
                _rodrigues(np.array([0.0, 0.0, 1.0]), float(v["wrist_yaw"]))
                @ _rodrigues(np.array([0.0, 1.0, 0.0]), -float(v["wrist_pitch"]))
                @ _rodrigues(np.array([1.0, 0.0, 0.0]), float(v["wrist_roll"]))
                @ self.tool_down
            )
            self.arm_goal = (p, R)
            self.torso_explicit = False
            self._arm_stall_hist.clear()
            self._arm_stalled = False
        if "tcp" in cmd:
            try:
                T = np.asarray(cmd["tcp"], dtype=float).reshape(4, 4)
            except (TypeError, ValueError) as exc:
                raise lb.Unsupported("tcp must be a 4x4 matrix") from exc
            if not np.all(np.isfinite(T)):
                raise lb.Unsupported("tcp: non-finite pose")
            self.arm_goal = (T[:3, 3].copy(), T[:3, :3].copy())
            self.torso_explicit = False
            self._arm_stall_hist.clear()
            self._arm_stalled = False
        if "base" in cmd:
            b = cmd["base"]
            if not isinstance(b, (list, tuple)) or len(b) != 3:
                raise lb.Unsupported("base must be [x, y, yaw]")
            vals = [float(x) for x in b]
            if not all(math.isfinite(x) for x in vals):
                raise lb.Unsupported("base: non-finite target")
            self.base_goal = (vals[0], vals[1], _wrap_pi(vals[2]))
            self._base_arrived_xy = False
            self._base_turning = False
            self._base_stall_hist.clear()
            self._base_stalled = False
        if "gripper" in cmd:
            grip = cmd["gripper"]
            val = next(iter(grip.values())) if isinstance(grip, dict) else grip
            if val not in ("open", "close"):
                raise lb.Unsupported(f"unsupported gripper command: {val!r}")
            closed = val == "close"
            changed = closed != self.closed
            self.closed = closed
            if changed:
                dt = 1.0 / float(self.u.control_freq)
                self.grip_steps = 0
                self.gap_prev = self._gap()
                for _ in range(GRIP_SETTLE_STEPS):
                    self.wait_until(None, dt, 600.0)
                    if self.grip_steps >= 3 and abs(self._gap() - self.gap_prev) < FINGER_SETTLE_M:
                        break
        return {"ok": True, "t": self._sim_time()}

    def _arm_action(self) -> np.ndarray:
        arm = np.zeros(6, dtype=float)
        if self.arm_goal is None:
            return arm
        pg_root, Rg_root = self.arm_goal
        p_root, R_root = self._root()
        pg_w = p_root + R_root @ pg_root
        Rg_w = R_root @ Rg_root
        p_ar, R_ar = self._mat(self.arm_root_link.pose)
        pg = R_ar.T @ (pg_w - p_ar)
        Rg = R_ar.T @ Rg_w
        p_tcp, R_tcp = self.tcp_world()
        pc = R_ar.T @ (p_tcp - p_ar)
        Rc = R_ar.T @ R_tcp
        if "body_translation" in self.ctrl_frame:
            dp = (Rc.T @ (pg - pc)) / self.pos_bound
        else:
            dp = (pg - pc) / self.pos_bound
        R_err = (Rc.T @ Rg) if "body_aligned_body_rotation" in self.ctrl_frame else (Rg @ Rc.T)
        rv = lb._rotvec(R_err)
        ang = float(np.linalg.norm(rv))
        if ang < 1e-9:
            dr = np.zeros(3, dtype=float)
        else:
            step_ang = min(ang, self.rot_bound)
            dr = _euler_xyz(_rodrigues(rv / ang, step_ang)) / self.rot_scale
        return np.concatenate([dp, dr])

    def _body_action(self) -> np.ndarray:
        if self.arm_goal is not None and not self.torso_explicit and self.torso_name is not None:
            t_lo, t_hi = self.qlim[self.torso_name]
            ideal = float(self.arm_goal[0][2]) - self.shoulder_zero_z + 0.15
            self.torso_goal = min(max(ideal, t_lo), t_hi) if math.isfinite(t_lo) and math.isfinite(t_hi) else ideal
        targets = {
            "head_pan_joint": self.head_goal[0],
            "head_tilt_joint": self.head_goal[1],
            self.torso_name: self.torso_goal,
        }
        return np.array([(targets[jn] - self._q(jn)) / self.body_bound for jn in self.body_names], dtype=float)

    def _base_action(self) -> np.ndarray:
        if self.base_goal is None:
            return np.zeros(2, dtype=float)
        gx, gy, gyaw = self.base_goal
        odom = self._odometry()
        x, y, yaw = odom["x"], odom["y"], odom["yaw"]
        dx, dy = gx - x, gy - y
        dist = math.hypot(dx, dy)
        eyaw = _wrap_pi(gyaw - yaw)
        if self._base_arrived_xy and dist > 0.04:
            self._base_arrived_xy = False
        if not self._base_arrived_xy:
            if dist <= BASE_AT_TARGET_M:
                self._base_arrived_xy = True
            else:
                hdg = math.atan2(dy, dx)
                eh = _wrap_pi(hdg - yaw)
                rev_eh = _wrap_pi(hdg + math.pi - yaw)
                if dist <= 0.35 and abs(eyaw) <= 0.35 and abs(rev_eh) <= 0.45:
                    vf = -min(self.base_v_max, 3.0 * dist) * max(0.0, math.cos(rev_eh))
                    om = max(-self.base_w_max, min(self.base_w_max, 4.5 * rev_eh))
                    return np.array([vf / self.base_v_max, om / self.base_w_max], dtype=float)
                if abs(eh) > 0.35:
                    self._base_turning = True
                elif abs(eh) < 0.18:
                    self._base_turning = False
                if self._base_turning:
                    om = max(-self.base_w_max, min(self.base_w_max, 4.5 * eh))
                    return np.array([0.0, om / self.base_w_max], dtype=float)
                vf = min(self.base_v_max, 3.0 * dist) * max(0.0, math.cos(eh))
                om = max(-self.base_w_max, min(self.base_w_max, 4.5 * eh))
                return np.array([vf / self.base_v_max, om / self.base_w_max], dtype=float)
        if abs(eyaw) > BASE_AT_TARGET_RAD:
            om = max(-self.base_w_max, min(self.base_w_max, 4.5 * eyaw))
            return np.array([0.0, om / self.base_w_max], dtype=float)
        return np.zeros(2, dtype=float)

    def _action(self) -> np.ndarray:
        arm = self._arm_action()
        grip = 1.0 if self.closed is None else (-1.0 if self.closed else 1.0)
        if not self.is_fetch:
            return np.clip(np.concatenate([arm, [grip]]), -1.0, 1.0).astype(np.float32)
        act = np.zeros(self.action_dim, dtype=float)
        parts = {"arm": arm, "gripper": np.array([grip]), "body": self._body_action(), "base": self._base_action()}
        for key, (lo, hi) in self.action_mapping.items():
            act[lo:hi] = parts[key]
        return np.clip(act, -1.0, 1.0).astype(np.float32)

    def _arm_error(self) -> tuple[float, float]:
        if self.arm_goal is None:
            return 0.0, 0.0
        T = self.tcp_root()
        pg, Rg = self.arm_goal
        dp = float(np.linalg.norm(pg - T[:3, 3]))
        dang = float(np.linalg.norm(lb._rotvec(Rg @ T[:3, :3].T)))
        return dp, dang

    def _moving(self) -> bool:
        if not self.is_fetch:
            return True
        if self.grip_steps < 3:
            return True
        if self.base_goal is not None and not self._base_stalled:
            odom = self._odometry()
            dist = math.hypot(self.base_goal[0] - odom["x"], self.base_goal[1] - odom["y"])
            eyaw = abs(_wrap_pi(self.base_goal[2] - odom["yaw"]))
            if dist > BASE_AT_TARGET_M or eyaw > BASE_AT_TARGET_RAD:
                return True
        if self.arm_goal is not None and not self._arm_stalled:
            dp, dang = self._arm_error()
            if dp > ARM_AT_TARGET_M or dang > ARM_AT_TARGET_RAD:
                return True
        if self.torso_explicit and self.torso_name is not None and not self._torso_stalled:
            if abs(self.torso_goal - self._q(self.torso_name)) > 0.003:
                return True
        return False

    def _step_once(self, dt: float) -> None:
        self.gap_prev = self._gap()
        self.obs, _rew, _term, _trunc, info = self.env.step(self._action())
        self.steps += 1
        self.grip_steps += 1
        self.t = self.steps * dt
        parsed = {}
        for k, v in info.items():
            sv = _scalar(v)
            if sv is not None:
                parsed[k] = sv
        self.last_info = parsed
        ok = bool(parsed.get("success", False))
        self.success_now = ok
        if ok and self.success_step is None:
            self.success_step = self.steps
            self._dump()
        if self.is_fetch:
            if self.base_goal is not None and not self._base_stalled:
                odom = self._odometry()
                dist = math.hypot(self.base_goal[0] - odom["x"], self.base_goal[1] - odom["y"])
                self._base_stall_hist.append((dist, odom["yaw"]))
                del self._base_stall_hist[:-STALL_WINDOW]
                if len(self._base_stall_hist) >= STALL_WINDOW:
                    dists = [d for d, _ in self._base_stall_hist]
                    yaws = [y for _, y in self._base_stall_hist]
                    net_yaw = abs(_wrap_pi(yaws[-1] - yaws[0]))
                    if dists[0] - dists[-1] < 0.004 and net_yaw < 0.02:
                        self._base_stalled = True
            if self.arm_goal is not None and not self._arm_stalled:
                self._arm_stall_hist.append(self._arm_error())
                del self._arm_stall_hist[:-STALL_WINDOW]
                if len(self._arm_stall_hist) >= STALL_WINDOW:
                    dp0, da0 = self._arm_stall_hist[0]
                    dp1, da1 = self._arm_stall_hist[-1]
                    if dp0 - dp1 < 0.002 and da0 - da1 < 0.015:
                        self._arm_stalled = True
            if self.torso_explicit and self.torso_name is not None and not self._torso_stalled:
                self._torso_stall_hist.append(abs(self.torso_goal - self._q(self.torso_name)))
                del self._torso_stall_hist[:-STALL_WINDOW]
                if len(self._torso_stall_hist) >= STALL_WINDOW and self._torso_stall_hist[0] - self._torso_stall_hist[-1] < 0.002:
                    self._torso_stalled = True
        if self.frame_dt > 0 and self.t >= self.next_frame:
            self._frame()

    def wait_until(self, until, seconds, wall_timeout) -> float:
        now = self._sim_time()
        target = (now if until is None else float(until)) + float(seconds)
        deadline = time.monotonic() + float(wall_timeout)
        dt = 1.0 / float(self.u.control_freq)
        while now < target - 1e-9:
            if self.is_fetch and not self._moving():
                self._toff += target - now
                self._dump()
                return target
            if self.steps >= self.max_steps or self.success_step is not None:
                self._dump()
                raise lb.EpisodeOver(
                    f"episode over at step {self.steps} (horizon {self.max_steps}, "
                    f"success {self.success_step is not None})"
                )
            self._step_once(dt)
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
            now = self._sim_time()
        self._dump()
        return now

    def _frame(self) -> None:
        from PIL import Image

        self.next_frame = self.t + self.frame_dt
        row = np.concatenate([self.image(c)[0] for c in self.cameras], 1)
        Image.fromarray(row).save(os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=90)
        self.n_frames += 1

    def _dump(self) -> None:
        rec = {"env": self.env_id, "task": self.env_id, "seed": self.seed, "robot": self.robot_uid,
               "lang": self.instruction, "horizon_steps": self.max_steps, "steps": self.steps,
               "sim_t": round(self.t, 3), "port_t": round(self._sim_time(), 3),
               "success_now": self.success_now, "success": self.success_step is not None,
               "success_step": self.success_step, "info": self.last_info, "n_frames": self.n_frames,
               "telemetry_frames": self.telemetry_frames, "body": self.body, "renderer": self.renderer_label,
               "official_comparable": self.renderer_mode == "native", "cameras": list(self.cameras)}
        self.sink.write(rec)

    def tcp_root(self):
        p0, R0 = self._root()
        p, R = self.tcp_world()
        T = np.eye(4)
        T[:3, :3] = R0.T @ R
        T[:3, 3] = R0.T @ (p - p0)
        return T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env", required=True)
    ap.add_argument("--robot", choices=["auto", "panda", "fetch"], default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21831)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = ManiSkill3Port(a.env, a.seed, a.out, float(os.environ.get("MS3_FRAME_DT", "0.25")), robot=a.robot)
    p0, R0 = bot._root()
    cams = {}
    for c in bot.cameras:
        T = bot._cam_pose(c)
        cams[c] = {"p": (R0.T @ (T[:3, 3] - p0)).tolist(), "R_cv": (R0.T @ T[:3, :3]).tolist(),
                   "fovy": bot.camera_fovy(c), "width": bot.cameras[c][0], "height": bot.cameras[c][1]}
    with open(os.path.join(a.out, "tcp_check0.json"), "w") as f:
        json.dump({"tcp_root": bot.tcp_root().tolist(), "joints": bot.joints(), "lang": bot.instruction,
                   "cameras_in_root": cams}, f)
    lb.serve(bot, a.host, a.port, banner=f"env={a.env} robot={bot.robot_uid} seed={a.seed} lang={bot.instruction!r}")


if __name__ == "__main__":
    main()
