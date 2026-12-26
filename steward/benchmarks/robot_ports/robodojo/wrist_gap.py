"""Offline X5 opening estimates from calibrated wrist depths. No action or gripper commands are used."""
import numpy as np

from check_fold_contact import finger_mesh


ROWS = np.arange(315, 480)
CUTS = (63, 69, 75)  # integer optical millimetres
OPTICAL = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.]])


def geometry(assets):
    """Use the common X5 wrist mount and the distal 15.1 mm used by the pad collision model."""
    from steward.ego.lite_port_motion import Rig, pose

    rig = Rig("robodojo-arx-x5")
    transforms = []
    for side, hand in zip("LR", ("left", "right")):
        c = rig.cams["cam_"+hand+"_wrist"]
        root = np.linalg.inv(rig.fk(side+"_link6", {}))
        transforms.append([root @ rig.fk(c["body"], {}) @ pose(c["mount"]) @ OPTICAL,
                           *(root @ rig.fk(side+f"_link{i}", {}) for i in (7, 8))])
    if not np.allclose(*transforms):
        raise ValueError("Expected symmetric X5 wrist mounts")
    camera, *links = transforms[0]
    meshes, rest = [], 0.
    for i, link in enumerate(links, 7):
        xyz = finger_mesh(assets, i).astype(float) @ link[:3, :3].T + link[:3, 3]
        sign = -1 if i == 7 else 1
        tip = xyz[xyz[..., 0] >= xyz[..., 0].max()-.0151]
        rest += 1000*(-sign*tip[:, 1]).min()
        # Both fingers move outward along image x to within 0.0004 mm over full travel.
        axis = np.array(rig.links[f"L_link{i}"]["joints"][0]["axis"])
        if not np.allclose(camera[:3, :3].T @ link[:3, :3] @ axis, [sign, 0, 0], atol=8e-6):
            raise ValueError("Expected lateral X5 prismatic axes")
        meshes.append(((xyz-camera[:3, 3]) @ camera[:3, :3]) * [1000*sign, 1000, 1000])
    return meshes, rest, 1000*(links[0][1, 3]-links[1][1, 3])


def section(triangles, slope, cutoff):
    """Intersect triangles with y=slope*z and clip the resulting segments at z=cutoff."""
    h = triangles[..., 1] - slope * triangles[..., 2]
    face, a = np.nonzero((h > 0) != np.roll(h > 0, -1, 1))
    b = (a+1) % 3
    s = h[face, a] / (h[face, a]-h[face, b])
    p, q = triangles[face, a], triangles[face, b]
    segments = (p+(q-p)*s[:, None]).reshape(-1, 2, 3)
    inside = segments[..., 2] < cutoff
    p, q = segments[inside[:, 0] != inside[:, 1]].transpose(1, 0, 2)
    edge = p+(q-p)*((cutoff-p[:, 2])/(q[:, 2]-p[:, 2]))[:, None]
    return np.vstack([segments[inside], edge])[:, [0, 2]]


def lookup(mesh, k, cutoff):
    """Invert projected inner/outer boundaries at integer pixel edges, relative to cx."""
    cols = np.arange(321)
    result = np.full((2, len(ROWS), len(cols), 2), np.nan)
    for row, y in enumerate(ROWS):
        x, z = section(mesh, (y+.5-k[1, 2])/k[1, 1], cutoff).T
        if not len(z):
            continue
        # min/max projection of each clipped segment occurs at an endpoint.
        # For the minimum projected x, the inverse is the maximum displacement.
        travel = cols[:, None]*z/k[0, 0] - x
        for edge, extrema in enumerate((np.argmax, np.argmin)):
            j = extrema(travel, axis=1)
            result[edge, row] = np.column_stack([travel[cols, j], z[j]])
    return result


def edge_estimates(scan, table, cutoff):
    """Estimate travel using both edges in every row. Ignore image clipping and inconsistent depth."""
    near = (scan > 0) & (scan < cutoff)
    edges = near.argmax(axis=2), 320-near[..., ::-1].argmax(axis=2)
    ii, jj = np.arange(len(scan))[:, None], np.arange(len(ROWS))[None, :]
    samples = []
    for side, col in enumerate(edges):
        q, z = table[side, jj, col].transpose(2, 0, 1)
        actual = scan[ii, jj, col-side]
        good = (col > 0) & (col < 320) & (abs(actual+.5-z) < 1.6) & (q >= -.25) & (q <= 44.25)
        samples.append(np.where(good, q, np.nan))
    return np.stack(samples, axis=1)


def fit(depth, finger, tables, fx):
    """One independent travel per frame. Refuse missing silhouettes instead of filling from commands."""
    scan = depth[:, :, 319::-1] if finger == 7 else depth[:, :, 320:]
    candidates = np.stack([edge_estimates(scan, table, cut)
                           for table, cut in zip(tables, CUTS, strict=True)], axis=1)
    missing = ~np.isfinite(candidates).any(axis=(2, 3)).all(axis=1)
    if missing.any():
        raise ValueError(f"Missing finger {finger} edges at frames {np.flatnonzero(missing)}")
    by_cut = np.nanmedian(candidates, axis=(2, 3))
    estimate = np.median(by_cut, axis=1)
    matching = abs(candidates-estimate[:, None, None, None]) < .2
    rows = matching.any(axis=(1, 2)).sum(axis=1)
    spread = by_cut.max(axis=1)-by_cut.min(axis=1)
    bad = (rows < 40) | (spread > .2)
    if bad.any():
        raise ValueError(f"Unstable finger {finger} fit at frames {np.flatnonzero(bad)}")
    # A one-pixel edge displacement moves the estimate at most z_cut/fx.
    # Add the entire inter-cut range. This sensitivity excludes mounting and calibration errors.
    return estimate.clip(0, 44), rows, spread + max(CUTS)/fx


def _simulation(replay, rest, separation):
    """Use recorded joint travel or project the frozen link7–link8 separation onto link6's y axis."""
    if "counts" in replay:
        q, counts = replay["joints"], replay["counts"]
        if (q.shape != (len(q), 16) or counts.shape != (len(q), 2)
                or not np.isfinite(q).all() or not np.isfinite(counts).all() or np.any(counts < 0)):
            raise ValueError("Expected finite X5 joints and paired attachment counts")
        return rest+1000*q.reshape(len(q), 2, 8)[..., 6:].sum(axis=2), counts > 0
    names, frames = list(replay["names"]), replay["frames"]
    if (len(set(names)) != len(names) or frames.shape != (len(frames), len(names), 4, 4)
            or not np.isfinite(frames).all()):
        raise ValueError("Expected synchronized X5 body transforms")
    gaps = []
    for side in "LR":
        flange, a, b = [frames[:, names.index(side+f"_link{i}")] for i in (6, 7, 8)]
        span = ((a[:, :3, 3]-b[:, :3, 3])*flange[:, :3, 1]).sum(axis=1)
        gaps.append(1000*span-separation+rest)
    return np.column_stack(gaps), None


def _metrics(rows):
    if not rows:
        return None
    errors = np.array([row["error_mm"] for row in rows])
    peak = rows[np.argmax(abs(errors))]
    return dict(hand_frames=len(rows), gap_mm=float(np.mean([r["gap_mm"] for r in rows])),
                sim_gap_mm=float(np.mean([r["sim_gap_mm"] for r in rows])), bias_mm=float(errors.mean()),
                mae_mm=float(abs(errors).mean()), p95_mm=float(np.percentile(abs(errors), 95)),
                max_mm=float(abs(errors).max()), worst_frame=peak["frame"], worst_hand=peak["hand"],
                beyond_sensitivity=sum(abs(r["error_mm"]) > r["sensitivity_mm"] for r in rows))


def measure(h5, assets, replay):
    """Return diagnostic opening errors for the paired prefix, in mm. Attachment flags come from simulation."""
    meshes, rest, separation = geometry(assets)
    gaps, attached = _simulation(replay, rest, separation)
    n = len(gaps)
    if n == 0 or h5["additional_info/frequency"][()] != 25:
        raise ValueError("Expected a populated 25 Hz replay")
    rows, tables = [], None
    for side, hand in enumerate(("left", "right")):
        prefix = f"vision/cam_{hand}_wrist/"
        k = h5[prefix+"intrinsic_matrix"][()]
        if k.shape != (3, 3) or not np.allclose(k, [[397.041279, 0, 320], [0, 397.041279, 240], [0, 0, 1]]):
            raise ValueError("Expected the paired X5 wrist intrinsics")
        stream = h5[prefix+"approximate_depths"]
        if (stream.ndim != 3 or stream.shape[0] < n or stream.shape[1:] != (480, 640)
                or stream.dtype != np.uint16):
            raise ValueError("Expected one 640x480 uint16 wrist depth per replay state")
        depth = stream[:n, ROWS[0]:, :]
        if tables is None:
            tables = [[lookup(mesh, k, cut) for cut in CUTS] for mesh in meshes]
        try:
            a, b = [fit(depth, i, tab, k[0, 0]) for i, tab in enumerate(tables, 7)]
        except ValueError as exc:
            raise ValueError(f"{hand} wrist: {exc}") from exc
        for t in range(n):
            gap = float(rest+a[0][t]+b[0][t])
            sim = float(gaps[t, side])
            rows.append(dict(frame=t, hand="LR"[side], q7_mm=float(a[0][t]), q8_mm=float(b[0][t]),
                             gap_mm=gap, sim_gap_mm=sim, error_mm=sim-gap,
                             sensitivity_mm=float(a[2][t]+b[2][t]), support_rows=int(min(a[1][t], b[1][t])),
                             attached=None if attached is None else bool(attached[t, side])))
    rows.sort(key=lambda row: row["frame"])
    summary = dict(frames=n, source="joints" if attached is not None else "link_transforms",
                   rest_gap_mm=float(rest), max_sensitivity_mm=max(r["sensitivity_mm"] for r in rows),
                   min_support_rows=min(r["support_rows"] for r in rows), all=_metrics(rows),
                   near_closed=_metrics([r for r in rows if r["gap_mm"] <= rest+.5]),
                   attached=_metrics([r for r in rows if r["attached"] is True]),
                   unattached=_metrics([r for r in rows if r["attached"] is False]))
    return summary, rows
