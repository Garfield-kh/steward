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

    Pure geometry helper (uses ``depth_to_odom`` and ``mask_points_3d`` only).
    """
    import json
    from pathlib import Path

    root = Path(data_dir)
    f0_path = root / "f0.npz"
    out = {}
    cam_files = {}
    if f0_path.is_file():
        with np.load(f0_path, allow_pickle=False) as f0:
            if "cameras_json" in f0:
                manifest = json.loads(str(f0["cameras_json"]))
                cam_files = dict(manifest.get("cameras") or {})
            if not cam_files:
                cam_name = str(f0["camera"]) if "camera" in f0 else "f0"
                cam_files = {cam_name: "f0.npz"}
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
                    rows.append({
                        "id": mid,
                        "label": label_map.get(str(mid), ""),
                        "px": px,
                        "median_odom": [round(float(v), 3) for v in med],
                        "bbox_min": [round(float(v), 3) for v in bmin],
                        "bbox_max": [round(float(v), 3) for v in bmax],
                    })
                rows.sort(key=lambda r: r["px"], reverse=True)
                entry["masks"] = rows[:max_masks]
            out[cam_name] = entry
    return out


def render_multiview_grid(data_dir, out_path="view.png", cell_size: int = 256, max_labels: int = 16) -> list:
    """Render all staged cameras side-by-side with SAM mask ID overlays into one image.

    Pure visualization helper (no task logic). Returns list of rendered camera names.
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
    tiles = []
    rendered = []
    palette = [
        (255, 80, 80), (80, 220, 120), (80, 160, 255), (255, 200, 60),
        (220, 100, 255), (60, 230, 230), (255, 140, 60), (180, 255, 80),
    ]
    for cam_name, fname in cam_files.items():
        cpath = root / fname
        if not cpath.is_file():
            continue
        with np.load(cpath, allow_pickle=False) as cf:
            if "rgb" not in cf:
                continue
            rgb = np.asarray(cf["rgb"], dtype=np.uint8)
            h, w = rgb.shape[:2]
            img = Image.fromarray(rgb).resize((cell_size, cell_size), Image.NEAREST)
            draw = ImageDraw.Draw(img)
            sx, sy = cell_size / float(w), cell_size / float(h)
            # Draw subtle 4x4 pixel coordinate grid
            for frac in (0.25, 0.5, 0.75):
                gx, gy = int(round(frac * cell_size)), int(round(frac * cell_size))
                draw.line([(gx, 0), (gx, cell_size)], fill=(120, 120, 120), width=1)
                draw.line([(0, gy), (cell_size, gy)], fill=(120, 120, 120), width=1)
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
            draw.rectangle([0, 0, cell_size, 16], fill=(0, 0, 0))
            draw.text((4, 2), cam_name[:34], fill=(255, 255, 255))
            tiles.append(img)
            rendered.append(cam_name)
    if tiles:
        canvas = Image.new("RGB", (cell_size * len(tiles), cell_size), (0, 0, 0))
        for idx, tile in enumerate(tiles):
            canvas.paste(tile, (idx * cell_size, 0))
        canvas.save(out_path)
    return rendered
