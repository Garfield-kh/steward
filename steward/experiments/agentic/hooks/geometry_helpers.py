"""Stateless pure-NumPy 3D geometry helpers for RGB-D perception cells."""
from __future__ import annotations

import numpy as np


def depth_to_odom(depth_mm, K, T_odom_camera) -> np.ndarray:
    """Backproject a depth image (in millimetres) into the odometry frame.

    Parameters
    ----------
    depth_mm:
        2D array of shape ``(H, W)`` with axial depth in millimetres. Values
        ``<= 0`` or non-finite produce ``np.nan`` in all three output coordinates.
    K:
        ``(3, 3)`` camera intrinsic matrix in OpenCV pixel coordinates
        (right=+X, down=+Y, forward=+Z).
    T_odom_camera:
        ``(4, 4)`` rigid transform mapping OpenCV camera coordinates to the
        odometry frame.

    Returns
    -------
    np.ndarray
        ``(H, W, 3)`` ``float64`` array of 3D points in odometry metres.
    """
    depth_arr = np.asarray(depth_mm, dtype=np.float64)
    if depth_arr.ndim != 2:
        raise ValueError(f"depth_mm must be 2D (H, W), got shape {depth_arr.shape}")

    k_mat = np.asarray(K, dtype=np.float64)
    if k_mat.shape != (3, 3) or not np.isfinite(k_mat).all():
        raise ValueError(f"K must be a finite (3, 3) matrix, got shape {k_mat.shape}")

    fx = float(k_mat[0, 0])
    fy = float(k_mat[1, 1])
    skew = float(k_mat[0, 1])
    cx = float(k_mat[0, 2])
    cy = float(k_mat[1, 2])
    if fx == 0.0 or fy == 0.0:
        raise ValueError("K focal lengths K[0, 0] and K[1, 1] must be non-zero")

    t_mat = np.asarray(T_odom_camera, dtype=np.float64)
    if t_mat.shape != (4, 4) or not np.isfinite(t_mat).all():
        raise ValueError(f"T_odom_camera must be a finite (4, 4) matrix, got shape {t_mat.shape}")

    h, w = depth_arr.shape
    depth_m = depth_arr * 0.001
    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    z = np.where(valid, depth_m, 0.0)

    u = np.arange(w, dtype=np.float64)[None, :]
    v = np.arange(h, dtype=np.float64)[:, None]
    y = (v - cy) * z / fy
    x = ((u - cx) * z - skew * y) / fx

    pts_cam = np.stack((x, y, z), axis=-1)
    rot = t_mat[:3, :3]
    trans = t_mat[:3, 3]
    pts_odom = pts_cam.reshape(-1, 3) @ rot.T + trans
    pts_odom = pts_odom.reshape(h, w, 3)
    pts_odom[~valid] = np.nan
    return pts_odom


def mask_points_3d(points_odom, mask) -> np.ndarray:
    """Extract finite 3D points from ``points_odom`` selected by a 2D mask.

    Parameters
    ----------
    points_odom:
        ``(H, W, 3)`` array of 3D points.
    mask:
        ``(H, W)`` boolean or binary array selecting pixels of interest.

    Returns
    -------
    np.ndarray
        ``(N, 3)`` ``float64`` array of selected finite points. Returns an
        empty ``(0, 3)`` ``float64`` array when no valid points are selected.
    """
    pts = np.asarray(points_odom, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[2] != 3:
        raise ValueError(f"points_odom must have shape (H, W, 3), got {pts.shape}")

    m = np.asarray(mask)
    if m.ndim != 2 or m.shape != pts.shape[:2]:
        raise ValueError(
            f"mask must have shape {pts.shape[:2]} matching points_odom, got {m.shape}"
        )

    selected = pts[m.astype(bool, copy=False)]
    if selected.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    finite = np.isfinite(selected).all(axis=1)
    out = selected[finite]
    if out.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    return np.ascontiguousarray(out, dtype=np.float64)


def summarize_cameras(data_dir, max_masks: int = 24) -> dict:
    """Summarize all staged cameras and 3D SAM mask centroids/bboxes in odometry frame.

    Pure geometry helper (uses ``depth_to_odom``, ``mask_points_3d``, and ``reachability_precheck``).
    When ``robot_json`` is present in ``f0.npz``, also returns compact ``_robot`` state and attaches
    calibrated reachability bounds to each 3D mask.
    """
    import json
    from pathlib import Path

    root = Path(data_dir)
    f0_path = root / "f0.npz"
    out = {}
    cam_files = {}
    robot_odom = None
    if f0_path.is_file():
        with np.load(f0_path, allow_pickle=False) as f0:
            if "cameras_json" in f0:
                manifest = json.loads(str(f0["cameras_json"]))
                cam_files = dict(manifest.get("cameras") or {})
            if not cam_files:
                cam_name = str(f0["camera"]) if "camera" in f0 else "f0"
                cam_files = {cam_name: "f0.npz"}
            if "robot_json" in f0:
                try:
                    rj = json.loads(str(f0["robot_json"]))
                    if isinstance(rj, dict):
                        robot_summary = {}
                        for k in ("odometry", "tcp", "tcp_left", "tcp_right", "grippers", "ee_contact"):
                            if k in rj:
                                robot_summary[k] = rj[k]
                        if robot_summary:
                            out["_robot"] = robot_summary
                        od = rj.get("odometry")
                        if isinstance(od, dict) and all(k in od for k in ("x", "y", "yaw")):
                            robot_odom = od
                except Exception:
                    pass
    for cam_name, fname in cam_files.items():
        cpath = root / fname
        if not cpath.is_file():
            continue
        with np.load(cpath, allow_pickle=False) as cf:
            depth = cf["depth_mm"]
            cloud = depth_to_odom(depth, cf["K"], cf["T_odom_camera"])
            valid_d = depth[depth > 0]
            entry = {
                "shape": list(depth.shape),
                "depth_m_range": (
                    [round(float(valid_d.min()) * 0.001, 3), round(float(valid_d.max()) * 0.001, 3)]
                    if valid_d.size else None
                ),
                "masks": [],
            }
            if "sam_mask" in cf:
                sm = np.asarray(cf["sam_mask"])
                labels_raw = json.loads(str(cf["labels_json"])) if "labels_json" in cf else []
                label_map = {}
                if isinstance(labels_raw, dict):
                    for k, v in labels_raw.items():
                        label_map[str(k)] = v
                elif isinstance(labels_raw, list):
                    for idx, item in enumerate(labels_raw):
                        if isinstance(item, dict):
                            mid = item.get("id", item.get("mask_id", idx + 1))
                            label_map[str(mid)] = item.get("label", item.get("name", ""))
                        else:
                            label_map[str(idx + 1)] = str(item)
                mids = [int(m) for m in np.unique(sm) if int(m) > 0]
                rows = []
                for mid in mids:
                    m = sm == mid
                    px = int(m.sum())
                    pts = mask_points_3d(cloud, m)
                    if len(pts) == 0:
                        continue
                    med = np.median(pts, axis=0)
                    bmin = pts.min(axis=0)
                    bmax = pts.max(axis=0)
                    row = {
                        "id": mid,
                        "label": label_map.get(str(mid), ""),
                        "px": px,
                        "median_odom": [round(float(v), 3) for v in med],
                        "bbox_min": [round(float(v), 3) for v in bmin],
                        "bbox_max": [round(float(v), 3) for v in bmax],
                    }
                    if robot_odom is not None:
                        try:
                            import math as _math
                            pre = reachability_precheck(med, robot_odom)
                            bx, by, bz = pre["target_base_xyz"]
                            rinfo = {
                                "ok": pre["reachable"],
                                "horiz_m": pre["horizontal_reach_m"],
                                "base_xyz": [round(bx, 3), round(by, 3), round(bz, 3)],
                                "bearing_deg": round(_math.degrees(_math.atan2(by, bx)), 1),
                            }
                            if not pre["reachable"]:
                                rinfo["suggested_base"] = pre["suggested_base_pose"]
                            row["reach"] = rinfo
                        except Exception:
                            pass
                    rows.append(row)
                rows.sort(key=lambda r: r["px"], reverse=True)
                entry["masks"] = rows[:max_masks]
            out[cam_name] = entry
    return out


def render_multiview_grid(data_dir, out_path=None, cell_size: int = 256, max_labels: int = 16, cameras=None) -> np.ndarray:
    """Render staged cameras side-by-side with SAM mask ID overlays into one RGB uint8 array.

    Pure visualization helper (no task logic). Saves to out_path only when provided.
    Optional ``cameras`` filters by exact name or substring (e.g. ``cameras=["eye_in_hand"]``).
    Assign the return value directly to ``view`` in ego_run_python so the model sees it.
    """
    import json
    from pathlib import Path
    from PIL import Image, ImageDraw

    root = Path(data_dir)
    f0_path = root / "f0.npz"
    cam_files = {}
    if f0_path.is_file():
        with np.load(f0_path, allow_pickle=False) as f0:
            if "cameras_json" in f0:
                manifest = json.loads(str(f0["cameras_json"]))
                cam_files = dict(manifest.get("cameras") or {})
            if not cam_files:
                cam_name = str(f0["camera"]) if "camera" in f0 else "f0"
                cam_files = {cam_name: "f0.npz"}
    if cameras is not None:
        wanted = [cameras] if isinstance(cameras, str) else list(cameras)
        filtered = {}
        for cam_name, fname in cam_files.items():
            if any(w == cam_name or w in cam_name for w in wanted):
                filtered[cam_name] = fname
        cam_files = filtered
    valid_items = []
    for cam_name, fname in cam_files.items():
        cpath = root / fname
        if cpath.is_file():
            valid_items.append((cam_name, cpath))
    if not valid_items:
        raise ValueError(f"render_multiview_grid found no valid RGB cameras in {data_dir}")
    if not isinstance(cell_size, int) or isinstance(cell_size, bool) or cell_size <= 0:
        raise ValueError("cell_size must be a positive integer")
    eff_cell = min(int(cell_size), max(1, 960 // max(1, len(valid_items))))
    tiles = []
    palette = [
        (255, 80, 80), (80, 220, 120), (80, 160, 255), (255, 200, 60),
        (220, 100, 255), (60, 230, 230), (255, 140, 60), (180, 255, 80),
    ]
    for cam_name, cpath in valid_items:
        with np.load(cpath, allow_pickle=False) as cf:
            if "rgb" not in cf:
                continue
            rgb = np.asarray(cf["rgb"], dtype=np.uint8)
            h, w = rgb.shape[:2]
            img = Image.fromarray(rgb).resize((eff_cell, eff_cell), Image.NEAREST)
            draw = ImageDraw.Draw(img)
            sx, sy = eff_cell / float(w), eff_cell / float(h)
            # Draw subtle 4x4 pixel coordinate grid
            for frac in (0.25, 0.5, 0.75):
                gx, gy = int(round(frac * eff_cell)), int(round(frac * eff_cell))
                draw.line([(gx, 0), (gx, eff_cell)], fill=(120, 120, 120), width=1)
                draw.line([(0, gy), (eff_cell, gy)], fill=(120, 120, 120), width=1)
            if "sam_mask" in cf:
                sm = np.asarray(cf["sam_mask"])
                mids = [int(m) for m in np.unique(sm) if int(m) > 0]
                mids.sort(key=lambda mid: int((sm == mid).sum()), reverse=True)
                for mid in mids[:max_labels]:
                    ys, xs = np.nonzero(sm == mid)
                    if ys.size == 0:
                        continue
                    col = palette[mid % len(palette)]
                    x0, x1 = int(xs.min() * sx), int(xs.max() * sx)
                    y0, y1 = int(ys.min() * sy), int(ys.max() * sy)
                    draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
                    cx, cy = int(float(xs.mean()) * sx), int(float(ys.mean()) * sy)
                    draw.rectangle([cx - 10, cy - 6, cx + 14, cy + 7], fill=(0, 0, 0))
                    draw.text((cx - 8, cy - 5), str(mid), fill=col)
            # Header bar with camera name
            draw.rectangle([0, 0, eff_cell, 16], fill=(0, 0, 0))
            draw.text((4, 2), cam_name[:34], fill=(255, 255, 255))
            tiles.append(img)
    if not tiles:
        raise ValueError(f"render_multiview_grid found no valid RGB cameras in {data_dir}")
    canvas = Image.new("RGB", (eff_cell * len(tiles), eff_cell), (0, 0, 0))
    for idx, tile in enumerate(tiles):
        canvas.paste(tile, (idx * eff_cell, 0))
    if out_path:
        canvas.save(out_path)
    return np.asarray(canvas, dtype=np.uint8)


def reachability_precheck(target_odom, T_odom_base, limits: dict | None = None) -> dict:
    """Pure workspace-geometry reachability precheck from robot calibration limits.

    Does NOT execute motion and does NOT guarantee collision-free clearance.
    Accepts T_odom_base as a 4x4 homogeneous matrix or odometry dict {'x','y','yaw'}.
    """
    import math

    p = np.asarray(target_odom, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(p)):
        raise ValueError("target_odom must contain 3 finite numbers")
    if isinstance(T_odom_base, dict):
        ox = float(T_odom_base["x"])
        oy = float(T_odom_base["y"])
        oyaw = float(T_odom_base["yaw"])
        c, s = math.cos(oyaw), math.sin(oyaw)
        t_bp = np.array(
            [[c, -s, 0.0, ox], [s, c, 0.0, oy], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    else:
        t_bp = np.asarray(T_odom_base, dtype=np.float64)
        if t_bp.shape != (4, 4) or not np.all(np.isfinite(t_bp)):
            raise ValueError("T_odom_base must be a 4x4 finite matrix or {'x','y','yaw'} dict")
        ox, oy = float(t_bp[0, 3]), float(t_bp[1, 3])
        oyaw = float(math.atan2(t_bp[1, 0], t_bp[0, 0]))

    lim = dict(limits or {})
    shoulder_x = float(lim.get("shoulder_x_m", 0.21))
    max_horiz = float(lim.get("max_horizontal_reach_m", 0.95))
    min_z = float(lim.get("min_z_m", 0.40))
    max_z = float(lim.get("max_z_m", 2.25))
    standoff = float(lim.get("standoff_m", shoulder_x + 0.34))

    local = np.linalg.inv(t_bp) @ np.array([p[0], p[1], p[2], 1.0], dtype=np.float64)
    bx, by, bz = float(local[0]), float(local[1]), float(local[2])
    horiz_reach = float(math.hypot(bx - shoulder_x, by))
    horiz_excess = max(0.0, horiz_reach - max_horiz)
    z_low_excess = max(0.0, min_z - bz)
    z_high_excess = max(0.0, bz - max_z)

    syaw = float(math.atan2(p[1] - oy, p[0] - ox))
    sx = float(p[0] - standoff * math.cos(syaw))
    sy = float(p[1] - standoff * math.sin(syaw))
    suggested_base = [round(sx, 4), round(sy, 4), round(syaw, 4)]

    constraints = []
    if horiz_excess > 0.0:
        constraints.append({
            "name": "horizontal_reach_m",
            "measured": round(horiz_reach, 4),
            "limit": round(max_horiz, 4),
            "excess": round(horiz_excess, 4),
            "suggestion": f"move base closer first, e.g. base={suggested_base}",
        })
    if z_low_excess > 0.0:
        constraints.append({
            "name": "min_z_m",
            "measured": round(bz, 4),
            "limit": round(min_z, 4),
            "excess": round(z_low_excess, 4),
            "suggestion": f"raise target z by at least {z_low_excess:.3f} m into [{min_z:.2f}, {max_z:.2f}] m",
        })
    if z_high_excess > 0.0:
        constraints.append({
            "name": "max_z_m",
            "measured": round(bz, 4),
            "limit": round(max_z, 4),
            "excess": round(z_high_excess, 4),
            "suggestion": f"lower target z by at least {z_high_excess:.3f} m into [{min_z:.2f}, {max_z:.2f}] m",
        })

    return {
        "reachable": len(constraints) == 0,
        "target_base_xyz": [round(bx, 4), round(by, 4), round(bz, 4)],
        "horizontal_reach_m": round(horiz_reach, 4),
        "limits": {
            "shoulder_x_m": round(shoulder_x, 4),
            "max_horizontal_reach_m": round(max_horiz, 4),
            "min_z_m": round(min_z, 4),
            "max_z_m": round(max_z, 4),
        },
        "excess": {
            "horizontal_reach_m": round(horiz_excess, 4),
            "min_z_m": round(z_low_excess, 4),
            "max_z_m": round(z_high_excess, 4),
        },
        "suggested_base_pose": suggested_base if horiz_excess > 0.0 else [round(ox, 4), round(oy, 4), round(oyaw, 4)],
        "constraints": constraints,
        "scope_note": "Workspace kinematics bounds only; does not guarantee collision-free clearance.",
    }


def orient_tcp(approach, jaw_axis=None, *, group: str = "robocasa", base_yaw: float = 0.0) -> list:
    """Return unit quaternion [w, x, y, z] in odometry frame from semantic approach & jaw_axis vectors.

    PandaOmron/LIBERO: local +Z = approach (finger pointing), local +Y = jaw_axis (finger opening/closing).
    Example: orient_tcp([0, 0, -1], [0, 1, 0]) straddles an X-aligned bar from above.
    """
    import math
    from scipy.spatial.transform import Rotation

    a = np.asarray(approach, dtype=np.float64).reshape(3)
    an = float(np.linalg.norm(a))
    if an < 1e-6 or not np.all(np.isfinite(a)):
        raise ValueError("approach vector must be finite and non-zero")
    a = a / an
    if jaw_axis is not None:
        j_raw = np.asarray(jaw_axis, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(j_raw)):
            raise ValueError("jaw_axis must be finite")
    else:
        cand = np.array([-math.sin(base_yaw), math.cos(base_yaw), 0.0], dtype=np.float64) if group == "robocasa" else np.array([math.cos(base_yaw), math.sin(base_yaw), 0.0], dtype=np.float64)
        if abs(float(np.dot(cand, a))) > 0.9:
            cand = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(np.dot(cand, a))) > 0.9:
                cand = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        j_raw = cand
    j_orth = j_raw - float(np.dot(j_raw, a)) * a
    jn = float(np.linalg.norm(j_orth))
    if jn < 1e-4:
        raise ValueError("jaw_axis must not be parallel to approach")
    j = j_orth / jn
    if group == "robotwin":
        rmat = np.column_stack([a, j, np.cross(a, j)])
    elif group == "robocasa":
        rmat = np.column_stack([j, np.cross(a, j), a])
    else:
        rmat = np.column_stack([np.cross(j, a), j, a])
    q_wxyz = np.roll(Rotation.from_matrix(rmat).as_quat(), 1)
    q_wxyz = q_wxyz / float(np.linalg.norm(q_wxyz))
    if q_wxyz[0] < 0:
        q_wxyz = -q_wxyz
    return [round(float(v), 6) for v in q_wxyz]
