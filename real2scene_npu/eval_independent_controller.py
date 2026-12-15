import json, math, os, pathlib, time
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"
import mujoco
import numpy as np

BASE = pathlib.Path("/data/home/g00826954/projects/real2scene_npu13/cleanroom/runs")

TASKS = [
    {
        "name": "ep091_v2",
        "xml": str(BASE / "v2_ep091_1213_210654/model.xml"),
        "robot": "franka",
        "obj": "yellow_block",
        "goal_body": "blue_cup",
        "goal_offset": [0.0, 0.0, 0.11],
        "grasp_z_off": -0.003,
        "hover_z": 0.16,
        "perturb_xy": 0.025,
        "success_type": "inside_cup",
        "cup_rim_z": 0.778,
        "tol_xy": 0.045,
    },
    {
        "name": "ep052_v2",
        "xml": str(BASE / "v2_ep052_v2_1214_013320/model.xml"),
        "robot": "franka",
        "obj": "cup_purple",
        "goal_xyz": [0.30, -0.40, 0.94],
        "grasp_z_off": 0.015,
        "hover_z": 0.16,
        "perturb_xy": 0.020,
        "success_type": "place_counter",
        "min_z": 0.86,
        "tol_xy": 0.08,
    },
    {
        "name": "ep089_v2",
        "xml": str(BASE / "v2_ep089_v2_1213_224909/model.xml"),
        "robot": "franka",
        "obj": "white_adapter_1",
        "goal_body": "purple_mat",
        "goal_offset": [0.0, 0.0, 0.05],
        "grasp_z_off": 0.000,
        "hover_z": 0.16,
        "perturb_xy": 0.020,
        "success_type": "place_xy",
        "tol_xy": 0.09,
    },
    {
        "name": "mustard_v2",
        "xml": str(BASE / "v2_mustard_1213_210645/model.xml"),
        "robot": "franka",
        "obj": "mustard_bottle",
        "goal_xyz": [0.145, 0.26, 0.80],
        "grasp_z_off": 0.05,
        "hover_z": 0.20,
        "perturb_xy": 0.025,
        "success_type": "place_xy",
        "tol_xy": 0.07,
    },
    {
        "name": "piper_pink_v2",
        "xml": str(BASE / "v2_piper_pink_v2_1214_012125/model.xml"),
        "robot": "piper_left",
        "obj": "pink_block_1",
        "goal_xyz": [-0.07, -0.27, 0.74],
        "grasp_z_off": -0.004,
        "hover_z": 0.12,
        "perturb_xy": 0.015,
        "success_type": "place_xy",
        "tol_xy": 0.06,
    },
    {
        "name": "piper_orange_v2",
        "xml": str(BASE / "v2_piper_orange_v2_1214_012124/model.xml"),
        "robot": "piper_right",
        "obj": "orange",
        "goal_body": "black_pan",
        "goal_offset": [0.0, 0.0, 0.06],
        "grasp_z_off": 0.005,
        "hover_z": 0.12,
        "perturb_xy": 0.025,
        "success_type": "place_xy",
        "tol_xy": 0.11,
    },
]


class Real2SceneEnv:
    def __init__(self, spec):
        self.spec = spec
        self.model = mujoco.MjModel.from_xml_path(spec["xml"])
        self.data = mujoco.MjData(self.model)
        self.robot = spec["robot"]
        self._setup_robot_indices()

    def _setup_robot_indices(self):
        m = self.model
        if self.robot == "franka":
            self.arm_acts = list(range(7))
            self.grip_acts = [7]
            self.grip_open = [float(m.actuator_ctrlrange[7, 1])]
            self.grip_close = [float(m.actuator_ctrlrange[7, 0])]
            self.ee_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
            self.tcp_local = np.array([0.0, 0.0, 0.103])
            self.q_bent = np.array([0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.78])
            self.rot_w = 0.30
        elif self.robot == "piper_left":
            self.arm_acts = list(range(6))
            self.grip_acts = [6, 7]
            self.grip_open = [float(m.actuator_ctrlrange[a, 1]) * 0.95 for a in self.grip_acts]
            self.grip_close = [float(m.actuator_ctrlrange[a, 0]) for a in self.grip_acts]
            self.ee_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_link6")
            self.tcp_local = np.array([0.0, 0.0, 0.135])
            self.q_bent = np.array([0.4, 1.3, -1.1, 0.0, 0.8, 0.0])
            self.rot_w = 0.10
        elif self.robot == "piper_right":
            self.arm_acts = list(range(8, 14))
            self.grip_acts = [14, 15]
            self.grip_open = [float(m.actuator_ctrlrange[a, 1]) * 0.95 for a in self.grip_acts]
            self.grip_close = [float(m.actuator_ctrlrange[a, 0]) for a in self.grip_acts]
            self.ee_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "R_link6")
            self.tcp_local = np.array([0.0, 0.0, 0.135])
            self.q_bent = np.array([-0.4, 1.3, -1.1, 0.0, 0.8, 0.0])
            self.rot_w = 0.10

        self.arm_qpos_idx = [m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in self.arm_acts]
        self.arm_dof_idx = [m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in self.arm_acts]
        self.obj_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.spec["obj"])
        self.obj_jnt = m.body_jntadr[self.obj_bid]
        self.obj_qpos = m.jnt_qposadr[self.obj_jnt]

    def reset(self, seed=0):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        if m.nkey > 0:
            mujoco.mj_resetDataKeyframe(m, d, 0)
            for k, a in enumerate(self.arm_acts):
                d.ctrl[a] = d.qpos[self.arm_qpos_idx[k]]
        else:
            for k, (a, qi) in enumerate(zip(self.arm_acts, self.arm_qpos_idx)):
                d.qpos[qi] = self.q_bent[k]
                d.ctrl[a] = self.q_bent[k]
        for ga, gv in zip(self.grip_acts, self.grip_open):
            d.ctrl[ga] = gv
        if seed > 0:
            rng = np.random.default_rng(1000 + seed * 37)
            r = self.spec["perturb_xy"]
            dx, dy = rng.uniform(-r, r, size=2)
            yaw = rng.uniform(-0.4, 0.4)
            d.qpos[self.obj_qpos + 0] += dx
            d.qpos[self.obj_qpos + 1] += dy
            q_orig = d.qpos[self.obj_qpos + 3 : self.obj_qpos + 7].copy()
            q_yaw = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            q_new = np.zeros(4)
            mujoco.mju_mulQuat(q_new, q_yaw, q_orig)
            d.qpos[self.obj_qpos + 3 : self.obj_qpos + 7] = q_new
        mujoco.mj_forward(m, d)
        for _ in range(150):
            mujoco.mj_step(m, d)
        return self.get_obs()

    def get_obs(self):
        obj_pos = self.data.xpos[self.obj_bid].copy()
        if "goal_body" in self.spec:
            gbid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.spec["goal_body"])
            goal_pos = self.data.xpos[gbid].copy() + np.array(self.spec["goal_offset"])
        else:
            goal_pos = np.array(self.spec["goal_xyz"], dtype=float)
        return {"obj_pos": obj_pos, "goal_pos": goal_pos}

    def _ik_from_q(self, target_pos, q_init, max_iter=200):
        m = self.model
        d_ik = mujoco.MjData(m)
        d_ik.qpos[:] = self.data.qpos[:]
        for k, qi in enumerate(self.arm_qpos_idx):
            d_ik.qpos[qi] = q_init[k]
        mujoco.mj_forward(m, d_ik)
        target_z_axis = np.array([0.0, 0.0, -1.0])
        for _ in range(max_iter):
            p = d_ik.xpos[self.ee_body]
            R = d_ik.xmat[self.ee_body].reshape(3, 3)
            tcp = p + R @ self.tcp_local
            err_p = target_pos - tcp
            cur_z = R[:, 2]
            err_r = np.cross(cur_z, target_z_axis)
            if np.linalg.norm(err_p) < 0.002 and np.linalg.norm(err_r) < 0.04:
                break
            jacp = np.zeros((3, m.nv))
            jacr = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d_ik, jacp, jacr, tcp, self.ee_body)
            J = np.vstack([jacp[:, self.arm_dof_idx], self.rot_w * jacr[:, self.arm_dof_idx]])
            err = np.concatenate([err_p, self.rot_w * err_r])
            lam = 0.025
            dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), err)
            dq = np.clip(dq, -0.18, 0.18)
            for k, qi in enumerate(self.arm_qpos_idx):
                d_ik.qpos[qi] += dq[k]
                jnt = m.actuator_trnid[self.arm_acts[k], 0]
                if m.jnt_limited[jnt]:
                    lo, hi = m.jnt_range[jnt]
                    d_ik.qpos[qi] = np.clip(d_ik.qpos[qi], lo, hi)
            mujoco.mj_forward(m, d_ik)
        p = d_ik.xpos[self.ee_body]
        R = d_ik.xmat[self.ee_body].reshape(3, 3)
        final_err = float(np.linalg.norm(target_pos - (p + R @ self.tcp_local)))
        return np.array([d_ik.qpos[qi] for qi in self.arm_qpos_idx]), final_err

    def solve_ik_topdown(self, target_pos):
        q_cur = np.array([self.data.qpos[qi] for qi in self.arm_qpos_idx])
        q1, e1 = self._ik_from_q(target_pos, q_cur)
        if e1 <= 0.005:
            return q1, e1
        q2, e2 = self._ik_from_q(target_pos, self.q_bent)
        return (q2, e2) if e2 < e1 else (q1, e1)

    def move_to_q(self, q_target, grip_vals, steps=220):
        q_start = np.array([self.data.qpos[qi] for qi in self.arm_qpos_idx])
        max_obj_z = float(self.data.xpos[self.obj_bid][2])
        for s in range(steps):
            alpha = min(1.0, (s + 1) / max(1, int(steps * 0.8)))
            q_cmd = (1 - alpha) * q_start + alpha * q_target
            for k, a in enumerate(self.arm_acts):
                self.data.ctrl[a] = q_cmd[k]
            for ga, gv in zip(self.grip_acts, grip_vals):
                self.data.ctrl[ga] = gv
            mujoco.mj_step(self.model, self.data)
            z = float(self.data.xpos[self.obj_bid][2])
            if z > max_obj_z:
                max_obj_z = z
        return max_obj_z

    def run_blind_controller(self, seed=0):
        obs = self.reset(seed=seed)
        obj0 = obs["obj_pos"].copy()
        goal = obs["goal_pos"].copy()
        z_hover = max(obj0[2], goal[2]) + self.spec["hover_z"]

        p_pre_grasp = np.array([obj0[0], obj0[1], z_hover])
        p_grasp = np.array([obj0[0], obj0[1], obj0[2] + self.spec["grasp_z_off"]])
        p_pre_place = np.array([goal[0], goal[1], z_hover])
        p_place = np.array([goal[0], goal[1], goal[2]])

        q1, e1 = self.solve_ik_topdown(p_pre_grasp)
        max_z = self.move_to_q(q1, self.grip_open, steps=240)
        q2, e2 = self.solve_ik_topdown(p_grasp)
        max_z = max(max_z, self.move_to_q(q2, self.grip_open, steps=220))
        max_z = max(max_z, self.move_to_q(q2, self.grip_close, steps=200))
        max_z = max(max_z, self.move_to_q(q1, self.grip_close, steps=240))
        q3, e3 = self.solve_ik_topdown(p_pre_place)
        max_z = max(max_z, self.move_to_q(q3, self.grip_close, steps=260))
        q4, e4 = self.solve_ik_topdown(p_place)
        max_z = max(max_z, self.move_to_q(q4, self.grip_close, steps=220))
        max_z = max(max_z, self.move_to_q(q4, self.grip_open, steps=150))
        max_z = max(max_z, self.move_to_q(q3, self.grip_open, steps=220))
        for _ in range(250):
            mujoco.mj_step(self.model, self.data)

        obj_end = self.data.xpos[self.obj_bid].copy()
        lift = float(max_z - obj0[2])
        if "goal_body" in self.spec:
            gbid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.spec["goal_body"])
            g_ref = self.data.xpos[gbid].copy()
        else:
            g_ref = goal
        xy_err = float(np.linalg.norm(obj_end[:2] - g_ref[:2]))
        stype = self.spec["success_type"]
        if stype == "inside_cup":
            ok = (xy_err < self.spec["tol_xy"]) and (obj_end[2] < self.spec["cup_rim_z"] - 0.015) and (lift >= 0.05)
        elif stype == "place_counter":
            ok = (xy_err < self.spec["tol_xy"]) and (obj_end[2] > self.spec["min_z"]) and (lift >= 0.18)
        else:
            ok = (xy_err < self.spec["tol_xy"]) and (lift >= 0.05)
        return {
            "seed": seed,
            "pass": bool(ok),
            "lift_m": round(lift, 4),
            "xy_err_m": round(xy_err, 4),
            "obj_end_z": round(float(obj_end[2]), 4),
            "max_ik_err_m": round(max(e1, e2, e3, e4), 4),
        }


t0 = time.time()
summary = {"total_episodes": 0, "total_pass": 0, "scenes": {}}
for spec in TASKS:
    env = Real2SceneEnv(spec)
    res_list = []
    for seed in range(5):
        r = env.run_blind_controller(seed=seed)
        res_list.append(r)
    n_pass = sum(1 for r in res_list if r["pass"])
    summary["total_episodes"] += len(res_list)
    summary["total_pass"] += n_pass
    summary["scenes"][spec["name"]] = {
        "pass_count": n_pass,
        "total": len(res_list),
        "rate_pct": round(100.0 * n_pass / len(res_list), 1),
        "episodes": res_list,
    }
    tags = [f"s{r['seed']}:{'OK' if r['pass'] else 'FAIL'}(lift={r['lift_m']},err={r['xy_err_m']},ik={r['max_ik_err_m']})" for r in res_list]
    print(f"[{spec['name']:16s}] {n_pass}/5 ({100.0*n_pass/5:.1f}%) | " + ", ".join(tags))

summary["overall_rate_pct"] = round(100.0 * summary["total_pass"] / summary["total_episodes"], 1)
summary["elapsed_s"] = round(time.time() - t0, 1)
out_p = pathlib.Path("/data/home/g00826954/projects/real2scene_npu13/independent_controller_eval.json")
out_p.write_text(json.dumps(summary, indent=2))
print(f"\nOVERALL: {summary['total_pass']}/{summary['total_episodes']} ({summary['overall_rate_pct']}%) in {summary['elapsed_s']}s")
