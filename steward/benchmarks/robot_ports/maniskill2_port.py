"""ManiSkill2 robot port: one ManiSkill2 (0.5) task episode behind Steward's HTTP robot port.

The episode is ManiSkill2's own environment (``gym.make(env_id, obs_mode="rgbd", control_mode="pd_ee_delta_pose")``),
``reset(seed=SEED)``, then at most ``max_episode_steps`` (200 for the tabletop tasks) official ``env.step`` calls at the
env's control frequency (20 Hz). Success: ``info["success"]`` of every step (ManiSkill2's ``evaluate()``), on the
evaluator channel only (``<out>/eval.json``).

Robot routes: as ``libero_port.serve``. ``/command`` {"tcp": 4x4 TCP pose (``panda_hand_tcp``) in the root frame
(``panda_link0``)} and/or {"gripper": open|close} -> the official 7-D action of ``pd_ee_delta_pose`` (frame ``ee``):
the position and axis-angle step from the achieved TCP pose in the TCP frame, divided by the controller's bounds
(``pos_upper`` 0.1 m, ``rot_bound`` 0.1 rad) and clipped to [-1, 1], and the gripper's normalized target (+1 open,
-1 closed; 0 holds the reset opening before any command).

Cameras (``MS_CAMERAS``, default ``base_camera``): the env's own sensor cameras at ``MS_IMG`` square (default 512; 0 keeps
the task size, 128),
RGB plus depth (``obs["image"][cam]``), poses from ``obs["camera_param"]`` (``extrinsic_cv``).

Usage: python maniskill2_port.py --env StackCube-v0 --seed 0 --port 21301 --out RUN
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_port as lb  # noqa: E402

BODY = os.environ.get("STEWARD_BODY", "maniskill2-panda")
CAMERAS = tuple(c for c in os.environ.get("MS_CAMERAS", "base_camera").split(",") if c)
IMG = int(os.environ.get("MS_IMG", "128"))
# ManiSkill2 names no task text; the port states each task's goal (its success check) as the instruction
TASK_TEXT = {
    "StackCube-v0": "pick up the red cube and place it on the green cube",
    "LiftCube-v0": "lift the red cube at least 0.2 m",  # LiftCube-v0: the cube 0.2 m up (goal_height) or more
}


class ManiSkill2Port(lb.LiberoPort):
    def __init__(self, env_id: str, seed: int, out: str, frame_dt: float):  # noqa: D107
        try:
            import gym
        except ImportError:
            import gymnasium as gym
        import mani_skill2.envs  # noqa: F401  (registers the envs)

        self.out, self.frame_dt = out, frame_dt
        os.makedirs(out, exist_ok=True)
        self.env_id, self.seed = env_id, seed
        self.instruction = os.environ.get("MS_LANG") or TASK_TEXT.get(env_id, "")
        # the sensor cameras at MS_IMG square (ManiSkill2's own camera_cfgs; 0 keeps the task size, 128): the
        # evaluation reads the simulator state, not the images, and a 4 cm cube is ~3 px wide at 128
        cfgs = {"camera_cfgs": {"width": IMG, "height": IMG}} if IMG > 0 else {}
        self.env = gym.make(env_id, obs_mode="rgbd", control_mode="pd_ee_delta_pose", **cfgs)
        res = self.env.reset(seed=seed)
        self.obs = res[0] if isinstance(res, tuple) else res
        self.u = self.env.unwrapped
        self.max_steps = int(self.env.spec.max_episode_steps)
        self.episode = f"maniskill2-{env_id}-s{seed}"
        imgs = self.obs["image"]
        self.cameras = {c: (int(imgs[c]["rgb"].shape[1]), int(imgs[c]["rgb"].shape[0])) for c in CAMERAS}
        self.robot = self.u.agent.robot
        self.tcp = self.u.tcp
        joints = [j.name for j in self.robot.get_active_joints()]
        self.qidx = {n: i for i, n in enumerate(joints)}
        self.arm_names = [f"panda_joint{i}" for i in range(1, 8)]
        self.finger_names = ["panda_finger_joint1", "panda_finger_joint2"]
        cfg = self.u.agent.controller.configs["arm"]
        self.pos_bound, self.rot_bound = float(cfg.pos_upper), float(cfg.rot_bound)
        self.arm_goal = None
        self.closed = None
        self.telemetry_frames = 0
        self.steps = 0
        self.t = 0.0
        self.success_now, self.success_step = False, None
        self.last_info = {}
        self.n_frames, self.next_frame = 0, 0.0
        self.renderer = None
        if frame_dt > 0:
            os.makedirs(os.path.join(out, "frames"), exist_ok=True)
            self._frame()
        self._dump()

    # ---- state ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _mat(pose):
        T = pose.to_transformation_matrix()
        return np.asarray(T[:3, 3], float), np.asarray(T[:3, :3], float)

    def _root(self):
        link0 = next(l for l in self.robot.get_links() if l.name == "panda_link0")
        return self._mat(link0.pose)

    def _q(self, name):
        return float(self.robot.get_qpos()[self.qidx[name]])

    def tcp_world(self):
        return self._mat(self.tcp.pose)

    def proprioception(self) -> dict:
        g = self.gripper()
        return {"stamp": self.t, "episode": self.episode, "joints": self.joints(), "grippers": {"gripper": g},
                "gripper": g, "odometry": {"x": 0.0, "y": 0.0, "yaw": 0.0, "sigma": {"pos": 0.0, "yaw": 0.0}}}

    def _cam_pose(self, cam):
        E = np.asarray(self.obs["camera_param"][cam]["extrinsic_cv"], float)  # world -> camera (OpenCV axes)
        if E.shape == (3, 4):
            E = np.vstack([E, [0, 0, 0, 1]])
        return np.linalg.inv(E)

    def camera_fovy(self, cam: str) -> float:
        K = np.asarray(self.obs["camera_param"][cam]["intrinsic_cv"], float)
        h = self.cameras[cam][1]
        return float(np.degrees(2.0 * np.arctan(0.5 * h / K[1, 1])))

    def kinematics(self) -> dict:
        poses = {c: self._cam_pose(c) for c in self.cameras}
        ref = next(iter(self.cameras))
        inv = np.linalg.inv(poses[ref])
        return {"stamp": self.t, "reference_camera": ref, "calibration_source": "rig_calibration",
                "camera_axes": "opencv_x_right_y_down_z_forward", "joint_encoders": self.joints(),
                "views": {c: {"camera_to_reference": np.round(inv @ poses[c], 12).tolist(), "width": w, "height": h}
                          for c, (w, h) in self.cameras.items()}}

    def image(self, cam: str):
        if cam not in self.cameras:
            raise KeyError(f"no camera {cam!r}; port cameras: {list(self.cameras)}")
        img = self.obs["image"][cam]
        rgb = np.asarray(img["rgb"])
        depth = np.asarray(img["depth"], dtype=np.float64)
        if depth.ndim == 3:
            depth = depth[..., 0]
        return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), depth

    # ---- commands ------------------------------------------------------------------------------------------------
    def command(self, cmd: dict) -> dict:
        unknown = sorted(set(cmd) - {"tcp", "gripper"})
        if unknown:
            raise lb.Unsupported(f"not translatable to ManiSkill2's pd_ee_delta_pose action: {unknown}")
        if "tcp" in cmd:
            T = np.asarray(cmd["tcp"], dtype=float).reshape(4, 4)
            if not np.all(np.isfinite(T)):
                raise lb.Unsupported("tcp: non-finite pose")
            p0, R0 = self._root()
            self.arm_goal = (p0 + R0 @ T[:3, 3], R0 @ T[:3, :3])
        if "gripper" in cmd:
            grip = cmd["gripper"]
            self.closed = (next(iter(grip.values())) if isinstance(grip, dict) else grip) == "close"
        return {"ok": True, "t": self.t}

    def _action(self) -> np.ndarray:
        arm = np.zeros(6)
        if self.arm_goal is not None:
            pc, Rc = self.tcp_world()
            dp = Rc.T @ (self.arm_goal[0] - pc) / self.pos_bound
            dr = lb._rotvec(Rc.T @ self.arm_goal[1]) / self.rot_bound
            arm = np.concatenate([dp, dr])
        grip = 1.0 if self.closed is None else -1.0 if self.closed else 1.0
        return np.clip(np.concatenate([arm, [grip]]), -1.0, 1.0)

    def wait_until(self, until, seconds, wall_timeout) -> float:
        target = (self.t if until is None else until) + seconds
        deadline = time.monotonic() + wall_timeout
        dt = 1.0 / float(self.u.control_freq)
        while self.t < target - 1e-9:
            if self.steps >= self.max_steps or self.success_step is not None:
                self._dump()
                raise lb.EpisodeOver(f"episode over at step {self.steps} (horizon {self.max_steps}, "
                                     f"success {self.success_step is not None})")
            out = self.env.step(self._action())
            self.obs, info = out[0], out[-1]
            self.steps += 1
            self.t = self.steps * dt
            self.last_info = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
                              for k, v in info.items() if np.isscalar(v)}
            if bool(info.get("success")) and self.success_step is None:
                self.success_step, self.success_now = self.steps, True
                self._dump()
            if self.frame_dt > 0 and self.t >= self.next_frame:
                self._frame()
            if time.monotonic() > deadline:
                self._dump()
                raise TimeoutError("clock wait timed out")
        self._dump()
        return self.t

    def _frame(self) -> None:
        from PIL import Image

        self.next_frame = self.t + self.frame_dt
        row = np.concatenate([self.image(c)[0] for c in self.cameras], 1)
        Image.fromarray(row).save(os.path.join(self.out, "frames", f"{self.n_frames:05d}.jpg"), quality=90)
        self.n_frames += 1

    def _dump(self) -> None:
        rec = {"env": self.env_id, "seed": self.seed, "lang": self.instruction, "horizon_steps": self.max_steps,
               "steps": self.steps, "sim_t": round(self.t, 3), "success_now": self.success_now,
               "success": self.success_step is not None, "success_step": self.success_step, "info": self.last_info,
               "n_frames": self.n_frames, "telemetry_frames": self.telemetry_frames, "body": BODY,
               "renderer": "native_sapien_lavapipe", "cameras": list(self.cameras)}
        tmp = os.path.join(self.out, "eval.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "eval.json"))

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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21301)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bot = ManiSkill2Port(a.env, a.seed, a.out, float(os.environ.get("MS_FRAME_DT", "0.25")))
    p0, R0 = bot._root()
    cams = {}
    for c in bot.cameras:
        T = bot._cam_pose(c)
        cams[c] = {"p": (R0.T @ (T[:3, 3] - p0)).tolist(), "R_cv": (R0.T @ T[:3, :3]).tolist(),
                   "fovy": bot.camera_fovy(c), "width": bot.cameras[c][0], "height": bot.cameras[c][1]}
    json.dump({"tcp_root": bot.tcp_root().tolist(), "joints": bot.joints(), "lang": bot.instruction,
               "cameras_in_root": cams}, open(os.path.join(a.out, "tcp_check0.json"), "w"))
    lb.serve(bot, a.host, a.port, banner=f"env={a.env} seed={a.seed} lang={bot.instruction!r}")


if __name__ == "__main__":
    main()
