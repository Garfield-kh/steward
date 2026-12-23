"""Core kinematics, embodiment auto-detection, active-set DLS-IK math, and visual/motion guards."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

import mujoco as mj
import numpy as np


class EmbodimentFamily(str, Enum):
    G1_DEX1 = "g1_dex1"
    G1_DEX3 = "g1_dex3"
    FRANKA_PANDA = "franka_panda"
    PIPER_6DOF = "piper_6dof"
    SO101_5DOF = "so101_5dof"
    DUAL_ARM_ALOHA = "dual_arm_aloha"
    GENERIC_ARM = "generic_arm"


@dataclass
class ChainSpec:
    name: str
    joint_ids: list[int]
    qpos_adrs: list[int]
    dof_adrs: list[int]
    act_ids: list[int]
    q_min: np.ndarray
    q_max: np.ndarray
    q_comfort: np.ndarray
    ee_body_id: int
    ee_local_offset: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    tcp_site_id: int | None = None
    gripper_act_ids: list[int] = field(default_factory=list)
    gripper_open_ctrl: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    gripper_close_ctrl: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))


@dataclass
class EmbodimentSpec:
    family: EmbodimentFamily
    default_keyframe: str | None
    chains: dict[str, ChainSpec]
    robot_body_ids: set[int]
    conveyor_act_ids: list[int] = field(default_factory=list)
    notes: str = ""


@dataclass
class IKResult:
    converged: bool
    q_sol: np.ndarray
    pos_err_m: float
    ori_err_rad: float
    iters: int
    chain_name: str = "arm"


def smoothstep5(s: float) -> float:
    """C2-continuous minimum-jerk ramp in [0, 1]."""
    x = float(np.clip(s, 0.0, 1.0))
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9 or not math.isfinite(n):
        return np.array([0.0, 0.0, -1.0], dtype=np.float64) if fallback is None else fallback.copy()
    return (v / n).astype(np.float64)


import math  # noqa: E402


def rot_error_vec(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """World-frame SO(3) log-map orientation error vector rotating R_cur -> R_des (robust at theta -> pi)."""
    R_err = np.asarray(R_des, dtype=np.float64) @ np.asarray(R_cur, dtype=np.float64).T
    tr = float(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(tr))
    if theta < 1e-6:
        return 0.5 * np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ], dtype=np.float64)
    if theta > np.pi - 0.15:
        # High-precision near-pi extraction: unit axis from symmetric part (R_err - cos*I)/(1 - cos) = v v^T,
        # exact angle from atan2(sin_theta, cos_theta), sign disambiguated from skew part.
        skew = np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ], dtype=np.float64)
        sin_t = 0.5 * float(np.linalg.norm(skew))
        theta_exact = float(np.arctan2(sin_t, tr))
        if sin_t > 1e-6:
            return (skew / (2.0 * sin_t)) * theta_exact
        M = 0.5 * (R_err + np.eye(3, dtype=np.float64))
        diag = np.maximum(0.0, np.diag(M))
        k = int(np.argmax(diag))
        v = M[:, k].copy()
        n_v = float(np.linalg.norm(v))
        if n_v < 1e-12:
            v = np.zeros(3, dtype=np.float64)
            v[k] = 1.0
        else:
            v /= n_v
        if float(np.dot(v, skew)) < -1e-12:
            v = -v
        return v * theta_exact
    axis = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ], dtype=np.float64) / (2.0 * np.sin(theta))
    return axis * theta


def approach_axis_error(axis_cur: np.ndarray, axis_des: np.ndarray) -> np.ndarray:
    """World-frame angular velocity error aligning unit axis_cur -> axis_des (free roll around axis)."""
    a = _unit(axis_cur)
    b = _unit(axis_des)
    c = np.cross(a, b)
    s = float(np.linalg.norm(c))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if s < 1e-7:
        if dot > 0.0:
            return np.zeros(3, dtype=np.float64)
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = _unit(np.cross(a, ortho))
        return ax * np.pi
    angle = float(np.arctan2(s, dot))
    return (c / s) * angle


def approach_axis_2dof_task(
    axis_cur: np.ndarray,
    axis_des: np.ndarray,
    Jr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact 2-DOF tangent-plane Jacobian & error aligning axis_cur -> axis_des with FREE roll."""
    a = _unit(axis_cur)
    e_omega = approach_axis_error(a, axis_des)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = _unit(np.cross(a, ref))
    t2 = _unit(np.cross(a, t1))
    B = np.vstack([t1, t2])
    return B @ Jr, B @ e_omega, float(np.linalg.norm(e_omega))


def dls_nullspace_step(
    J: np.ndarray,
    err: np.ndarray,
    q: np.ndarray,
    q_comfort: np.ndarray,
    q_min: np.ndarray,
    q_max: np.ndarray,
    *,
    damping: float = 0.02,
    null_gain: float = 0.14,
    max_step: float = 0.25,
    joint_weights: np.ndarray | None = None,
    locked_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Active-set joint-limit DLS-IK step with bounded SVD orthogonal nullspace projection."""
    m_dim, n_dof = J.shape
    w_vec = np.ones(n_dof, dtype=np.float64) if joint_weights is None else np.maximum(1e-4, np.asarray(joint_weights, dtype=np.float64))
    err_norm = float(np.linalg.norm(err))
    eff_damp = max(0.015, min(damping, 0.20 * err_norm + 0.015))

    def _solve_masked(free_mask: np.ndarray) -> np.ndarray:
        if not np.any(free_mask):
            return np.zeros(n_dof, dtype=np.float64)
        W_inv_diag = np.where(free_mask, 1.0 / w_vec, 0.0)
        J_eff = J * free_mask[None, :]
        JW = J_eff * W_inv_diag[None, :]
        A = JW @ J_eff.T + (eff_damp * eff_damp) * np.eye(m_dim, dtype=np.float64)
        J_pinv = (W_inv_diag[:, None] * J_eff.T) @ np.linalg.solve(A, np.eye(m_dim, dtype=np.float64))
        dq_p = J_pinv @ err
        p_norm = float(np.max(np.abs(dq_p))) if dq_p.size else 0.0
        if p_norm > max_step:
            dq_p = dq_p * (max_step / p_norm)

        # Bounded SVD nullspace on free joints only (machine-precision rank tolerance so ||J*dq_n|| < 1e-12!)
        free_idx = np.flatnonzero(free_mask)
        J_sub = J[:, free_idx]
        _, S, Vt = np.linalg.svd(J_sub, full_matrices=True)
        tol_s = max(1e-14, 1e-12 * float(S[0])) if S.size else 1e-14
        rank = int(np.sum(S > tol_s))
        dq_n = np.zeros(n_dof, dtype=np.float64)
        if rank < len(free_idx):
            V_null = Vt[rank:, :]
            span = np.maximum(1e-3, q_max - q_min)
            mid = 0.5 * (q_min + q_max)
            margin = np.minimum(q - q_min, q_max - q) / (0.5 * span)
            limit_push = np.where(margin < 0.12, (mid - q) * (0.12 - margin) * 1.5, 0.0)
            raw_sub = (null_gain * (q_comfort - q) + limit_push)[free_idx]
            dq_n_sub = V_null.T @ (V_null @ raw_sub)
            n_norm = float(np.max(np.abs(dq_n_sub))) if dq_n_sub.size else 0.0
            max_null = min(0.06, 0.4 * max_step)
            if n_norm > max_null:
                dq_n_sub = dq_n_sub * (max_null / n_norm)
            dq_n[free_idx] = dq_n_sub
        return dq_p + dq_n

    free = np.ones(n_dof, dtype=bool)
    if locked_mask is not None:
        free = free & (~np.asarray(locked_mask, dtype=bool))
    dq = _solve_masked(free)
    accum_fixed = np.zeros(n_dof, dtype=np.float64)
    for _ in range(n_dof):
        # Catch both currently-bound joints pushing outward AND predicted bound crossings!
        at_bound = ((q <= q_min + 1e-5) & (dq < 0.0)) | ((q >= q_max - 1e-5) & (dq > 0.0))
        crossing = ((q + dq) < q_min - 1e-6) | ((q + dq) > q_max + 1e-6)
        newly_blocked = (at_bound | crossing) & free
        if not np.any(newly_blocked):
            break
        q_trial = np.clip(q + dq, q_min, q_max)
        accum_fixed = np.where(newly_blocked, q_trial - q, accum_fixed)
        free = free & (~newly_blocked)
        if not np.any(free):
            dq = accum_fixed.copy()
            break
        rem_err = err - J @ accum_fixed
        W_inv_diag = np.where(free, 1.0 / w_vec, 0.0)
        J_eff = J * free[None, :]
        JW = J_eff * W_inv_diag[None, :]
        A = JW @ J_eff.T + (eff_damp * eff_damp) * np.eye(m_dim, dtype=np.float64)
        dq_rem = (W_inv_diag[:, None] * J_eff.T) @ np.linalg.solve(A, rem_err)
        r_norm = float(np.max(np.abs(dq_rem))) if dq_rem.size else 0.0
        if r_norm > max_step:
            dq_rem = dq_rem * (max_step / r_norm)
        dq = accum_fixed + np.where(free, dq_rem, 0.0)

    return np.clip(q + dq, q_min, q_max)


def actuator_ctrl_limits(m: mj.MjModel, act_id: int) -> tuple[float, float]:
    """Return actuator command limits (properly handling tendon/site/joint actuators without mixing units)."""
    if bool(m.actuator_ctrllimited[act_id]):
        lo, hi = float(m.actuator_ctrlrange[act_id, 0]), float(m.actuator_ctrlrange[act_id, 1])
        if hi > lo + 1e-6:
            return lo, hi
    if int(m.actuator_trntype[act_id]) == int(mj.mjtTrn.mjTRN_JOINT):
        jid = int(m.actuator_trnid[act_id, 0])
        if jid >= 0 and bool(m.jnt_limited[jid]):
            return float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
    return -3.14159, 3.14159


def actuator_joint_and_limits(m: mj.MjModel, act_id: int) -> tuple[int, float, float]:
    """Return (joint_id, q_min, q_max) for a joint-transmission actuator."""
    if int(m.actuator_trntype[act_id]) != int(mj.mjtTrn.mjTRN_JOINT):
        raise ValueError(f"Actuator {act_id} is not a joint actuator (trntype={int(m.actuator_trntype[act_id])})")
    jid = int(m.actuator_trnid[act_id, 0])
    lo, hi = actuator_ctrl_limits(m, act_id)
    if jid >= 0 and bool(m.jnt_limited[jid]):
        jlo, jhi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
        lo = max(lo, jlo)
        hi = min(hi, jhi)
    if hi <= lo + 1e-6:
        lo, hi = -3.14159, 3.14159
    return jid, lo, hi


def tcp_kinematics(m: mj.MjModel, d: mj.MjData, ch: ChainSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (pos, rotmat) of chain TCP, honoring declared MJCF tcp_site_id when present."""
    if ch.tcp_site_id is not None and ch.tcp_site_id >= 0:
        return d.site_xpos[ch.tcp_site_id].copy(), d.site_xmat[ch.tcp_site_id].reshape(3, 3).copy()
    R = d.xmat[ch.ee_body_id].reshape(3, 3).copy()
    p = d.xpos[ch.ee_body_id] + R @ ch.ee_local_offset
    return p, R


def tcp_jacobian(
    m: mj.MjModel,
    d: mj.MjData,
    ch: ChainSpec,
    jacp: np.ndarray,
    jacr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (Jp, Jr) for chain TCP (using mj_jacSite when tcp_site_id is set)."""
    if ch.tcp_site_id is not None and ch.tcp_site_id >= 0:
        mj.mj_jacSite(m, d, jacp, jacr, ch.tcp_site_id)
    else:
        p, _ = tcp_kinematics(m, d, ch)
        mj.mj_jac(m, d, jacp, jacr, p, ch.ee_body_id)
    return jacp[:, ch.dof_adrs], jacr[:, ch.dof_adrs]


def _collect_robot_bodies(m: mj.MjModel) -> set[int]:
    """Identify all body IDs belonging to actuated robots (excluding conveyor rollers)."""
    act_bodies: set[int] = set()
    for a in range(m.nu):
        an = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").lower()
        if any(k in an for k in ("belt", "conv", "roller")):
            continue
        if int(m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_JOINT):
            jid = int(m.actuator_trnid[a, 0])
            if jid >= 0:
                bid = int(m.jnt_bodyid[jid])
                if bid > 0:
                    act_bodies.add(bid)
    out = set(act_bodies)
    for b in range(1, m.nbody):
        cur = b
        while cur > 0:
            if cur in act_bodies:
                out.add(b)
                break
            cur = int(m.body_parentid[cur])
    return out


def detect_embodiment(m: mj.MjModel) -> EmbodimentSpec:
    """Classify robot embodiment strictly from MJCF actuators, transmissions, and bodies."""
    act_names = [(i, mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, i) or "") for i in range(m.nu)]
    act_lower = [(i, n.lower()) for i, n in act_names]
    conveyor_acts = [i for i, nl in act_lower if any(k in nl for k in ("belt", "conv", "roller"))]
    robot_bodies = _collect_robot_bodies(m)
    body_lower = {(mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or "").lower() for b in range(1, m.nbody)}

    kfs = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_KEY, i) or "" for i in range(m.nkey)]
    default_kf = "stand" if "stand" in kfs else ("arm_home" if "arm_home" in kfs else (kfs[0] if kfs else None))

    # 1. Unitree G1 Humanoid
    has_g1 = (
        any("left_shoulder_pitch" in nl for _, nl in act_lower)
        and any("right_shoulder_pitch" in nl for _, nl in act_lower)
    ) or ("torso_link" in body_lower and "pelvis" in body_lower)
    if has_g1:
        has_dex1 = any("dex1" in nl for _, nl in act_lower)
        fam = EmbodimentFamily.G1_DEX1 if has_dex1 else EmbodimentFamily.G1_DEX3
        return EmbodimentSpec(
            family=fam,
            default_keyframe="stand" if "stand" in kfs else default_kf,
            chains={},
            robot_body_ids=robot_bodies,
            conveyor_act_ids=conveyor_acts,
            notes="Unitree G1 humanoid detected from torso_link and bilateral shoulder actuators",
        )

    # 2. Fixed Dual-Arm Tabletop (ALOHA / VX300s / bimanual)
    non_conv = [(i, nl) for i, nl in act_lower if i not in conveyor_acts]
    left_acts = [i for i, nl in non_conv if nl.startswith(("arm_left/", "left_", "l_"))]
    right_acts = [i for i, nl in non_conv if nl.startswith(("arm_right/", "right_", "r_"))]
    if len(left_acts) >= 5 and len(right_acts) >= 5:
        return EmbodimentSpec(
            family=EmbodimentFamily.DUAL_ARM_ALOHA,
            default_keyframe=default_kf,
            chains={},
            robot_body_ids=robot_bodies,
            conveyor_act_ids=conveyor_acts,
            notes="Dual-arm tabletop robot detected from paired left/right actuator namespaces",
        )

    # 3. SO-101 5-DOF arm (validate complete 5-joint kinematic signature!)
    all_names_str = " ".join(nl for _, nl in non_conv)
    so101_req = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
    if all(tok in all_names_str for tok in so101_req):
        return EmbodimentSpec(
            family=EmbodimentFamily.SO101_5DOF,
            default_keyframe=default_kf,
            chains={},
            robot_body_ids=robot_bodies,
            conveyor_act_ids=conveyor_acts,
            notes="SO-101 5-DOF arm detected from complete 5-joint signature",
        )

    # 4. Piper 6-DOF arm (validate 6 hinge arm joints!)
    hinge_arm_acts = [
        i for i, nl in non_conv
        if int(m.actuator_trntype[i]) == int(mj.mjtTrn.mjTRN_JOINT)
        and int(m.jnt_type[int(m.actuator_trnid[i, 0])]) == int(mj.mjtJoint.mjJNT_HINGE)
        and not any(k in nl for k in ("grip", "finger", "jaw"))
    ]
    joint_names = {
        (mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[i, 0])) or "").lower()
        for i, _ in non_conv
        if int(m.actuator_trntype[i]) == int(mj.mjtTrn.mjTRN_JOINT) and int(m.actuator_trnid[i, 0]) >= 0
    }
    if len(hinge_arm_acts) == 6 and (
        any("arm_act1" in nl or "piper" in nl for _, nl in non_conv)
        or (any("joint6" in jn for jn in joint_names) and not any("joint7" in jn for jn in joint_names))
    ):
        return EmbodimentSpec(
            family=EmbodimentFamily.PIPER_6DOF,
            default_keyframe=default_kf,
            chains={},
            robot_body_ids=robot_bodies,
            conveyor_act_ids=conveyor_acts,
            notes="Piper 6-DOF arm detected with verified 6-hinge chain",
        )

    # 5. Franka Panda 7-DOF (explicit signature: 7 arm joints + panda/hand/actuator1..7/tendon gripper)
    has_franka_sig = (
        len(hinge_arm_acts) == 7
        and (
            any("panda" in bn or "arm_hand" in bn or "link7" in bn for bn in body_lower)
            or any("arm_actuator7" in nl or "joint7" in nl for _, nl in non_conv)
        )
    )
    if has_franka_sig:
        return EmbodimentSpec(
            family=EmbodimentFamily.FRANKA_PANDA,
            default_keyframe=default_kf,
            chains={},
            robot_body_ids=robot_bodies,
            conveyor_act_ids=conveyor_acts,
            notes="Franka Panda 7-DOF arm detected",
        )

    return EmbodimentSpec(
        family=EmbodimentFamily.GENERIC_ARM,
        default_keyframe=default_kf,
        chains={},
        robot_body_ids=robot_bodies,
        conveyor_act_ids=conveyor_acts,
        notes="Generic single-arm tabletop fallback",
    )


def check_main_cam_occlusion(
    m: mj.MjModel,
    d: mj.MjData,
    robot_body_ids: set[int],
    target_points: Sequence[np.ndarray],
    *,
    cam_name: str = "main_cam",
) -> dict[str, Any]:
    """Check whether robot torso/body occludes `main_cam` line-of-sight to task points."""
    cam_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id < 0 or not target_points:
        return {"checked": False, "occluded_frac": 0.0, "blocked_by_robot": False, "blockers": []}
    cam_pos = d.cam_xpos[cam_id].copy()
    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    blocked = 0
    blockers: list[str] = []
    for pt in target_points:
        p = np.asarray(pt, dtype=np.float64)
        vec = p - cam_pos
        dist = float(np.linalg.norm(vec))
        if dist < 1e-4:
            continue
        geomid = np.array([-1], dtype=np.int32)
        hit = mj.mj_ray(m, d, cam_pos, vec / dist, geomgroup, 1, -1, geomid)
        if 0.0 < hit < dist - 0.03 and geomid[0] >= 0:
            bid = int(m.geom_bodyid[int(geomid[0])])
            if bid in robot_body_ids:
                bn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bid) or "").lower()
                if any(k in bn for k in ("torso", "pelvis", "waist", "hip", "back", "chest", "head", "shoulder")):
                    blocked += 1
                    blockers.append(bn)
    frac = blocked / max(1, len(target_points))
    return {
        "checked": True,
        "occluded_frac": round(frac, 3),
        "blocked_by_robot": frac > 0.25,
        "blockers": sorted(set(blockers)),
    }


class BaseEmbodimentController:
    """Common interface for all per-embodiment IK & trajectory controllers."""

    def __init__(self, m: mj.MjModel, d: mj.MjData, spec: EmbodimentSpec, keyframe: str | None = None):
        self.m = m
        self.d = d
        self.spec = spec
        self.keyframe = keyframe or spec.default_keyframe
        self.ctrl_log: list[np.ndarray] = []
        self.dt = float(m.opt.timestep)
        self.reset()

    def reset(self) -> None:
        mj.mj_resetData(self.m, self.d)
        if self.keyframe:
            kid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_KEY, self.keyframe)
            if kid >= 0:
                mj.mj_resetDataKeyframe(self.m, self.d, kid)
        elif self.m.nkey > 0:
            mj.mj_resetDataKeyframe(self.m, self.d, 0)
        mj.mj_forward(self.m, self.d)
        self.ctrl_log.clear()

    def step_ctrl(self, u: np.ndarray) -> None:
        u_arr = np.asarray(u, dtype=np.float64).copy()
        self.d.ctrl[:] = u_arr
        mj.mj_step(self.m, self.d)
        self.ctrl_log.append(u_arr)

    def hold_steps(self, u: np.ndarray, duration_s: float) -> None:
        n = max(1, int(round(duration_s / self.dt)))
        for _ in range(n):
            self.step_ctrl(u)

    def set_conveyor_velocity(self, u: np.ndarray, omega_rad_s: float) -> np.ndarray:
        """Set all detected conveyor roller velocity actuators in `u` (clipped to actuator ctrlrange)."""
        out = np.asarray(u, dtype=np.float64).copy()
        for aid in self.spec.conveyor_act_ids:
            lo, hi = actuator_ctrl_limits(self.m, aid)
            out[aid] = float(np.clip(omega_rad_s, lo, hi))
        return out

    def export_ctrl_npz(self, out_path: str | Any) -> dict[str, Any]:
        arr = np.asarray(self.ctrl_log, dtype=np.float64)
        np.savez(str(out_path), ctrl=arr, dt=np.float64(self.dt))
        return {
            "path": str(out_path),
            "steps": int(arr.shape[0]),
            "nu": int(arr.shape[1]) if arr.ndim == 2 else 0,
            "duration_s": round(float(arr.shape[0]) * self.dt, 3),
            "embodiment": self.spec.family.value,
        }
