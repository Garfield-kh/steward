"""Measure intersections of the recorded garment surface with the four X5 pad boxes.

Supply trajectory.npz written by replay_fold.py. A triangle counts once per pad
if it enters the box interior. Area is the clipped cloth area, summed over all
such pairs. Depth is the maximum distance of any cloth point inside the pad to
the nearest box face, capped by the smallest pad half-extent. These sampled
poses exclude cloth thickness and motion between frames. With --finger-surfaces,
also count strict triangle crossings against the complete link7 and link8 STLs
on both hands, including areas outside the four pad boxes. With --finger-hulls,
check the convex hull of each complete finger separately from its visible shell.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


PADS = ("L_link7", "L_link8", "R_link7", "R_link8")
JOINTS = [f"{side}_joint{i}" for side in "LR" for i in range(1, 9)]


def finger_mesh(assets, index):
    """Read the X5 finger triangles in their local link frame, in metres."""
    path = assets/"Robots/x5/meshes"/f"link{index}.STL"
    with path.open("rb") as stream:
        stream.seek(80)
        count = int.from_bytes(stream.read(4), "little")
        record = [("normal", "<3f4"), ("points", "<f4", (3, 3)), ("tag", "<u2")]
        records = np.fromfile(stream, dtype=record)
    points = records["points"]
    if not count or path.stat().st_size != 84 + 50*count or not np.isfinite(points).all():
        raise ValueError(f"Invalid binary X5 mesh at {path}")
    return points


def pad_boxes(assets):
    """Match the distal 15.1 mm of the X5 collision mesh used by packed_link."""
    boxes = {}
    for index in (7, 8):
        points = finger_mesh(assets, index).reshape(-1, 3)
        distal = points[points[:, 0] >= points[:, 0].max() - .0151]
        lo, hi = distal.min(axis=0), distal.max(axis=0)
        if np.any(hi <= lo):
            raise ValueError(f"Empty X5 finger pad for link{index}")
        boxes[index] = ((lo+hi)/2, (hi-lo)/2)
    return boxes


def triangle_depth(tri, half):
    """Largest uniform inward offset of all six faces that still meets each triangle."""
    # Triangle-box separating axes stay fixed as the box shrinks. Eroding by d
    # decreases its support on axis n by d * sum(abs(n)).
    edge = np.roll(tri, -1, axis=1) - tri
    basis = np.eye(3)
    axes = np.concatenate((np.broadcast_to(basis, tri.shape),
                           np.cross(edge[:, :1], edge[:, 1:2]),
                           np.cross(edge[:, :, None], basis).reshape(len(tri), 9, 3)), axis=1)
    proj = axes @ tri.transpose(0, 2, 1)
    margin = abs(axes) @ half - np.maximum(proj.min(axis=2), -proj.max(axis=2))
    scale = abs(axes).sum(axis=2)
    limits = np.divide(margin, scale, out=np.full_like(margin, np.inf), where=scale > 0)
    return np.clip(limits.min(axis=1), 0., half.min())


def clipped_areas(tri, half):
    """Clip intersecting triangles to the six pad planes and sum their triangle fans."""
    poly = tri
    for axis in range(3):
        for sign in (-1, 1):
            d = sign*poly[:, :, axis] - half[axis]
            inside = d <= 0
            if inside.all():
                continue
            crosses = inside != np.roll(inside, -1, axis=1)
            # Each edge emits its inside start and, if crossing, its intersection.
            end = np.cumsum(inside.astype(int) + crosses, axis=1)
            out = np.zeros((len(poly), poly.shape[1]+1, 3), dtype=float)
            i, j = np.nonzero(inside)
            out[i, end[i, j]-1-crosses[i, j]] = poly[i, j]
            i, j = np.nonzero(crosses)
            k = (j+1) % poly.shape[1]
            t = d[i, j] / (d[i, j]-d[i, k])
            out[i, end[i, j]-1] = poly[i, j] + (poly[i, k]-poly[i, j])*t[:, None]
            # Closing a shorter polygon with copies of its first vertex adds zero area.
            i, j = np.nonzero(np.arange(out.shape[1]) >= end[:, -1:])
            out[i, j] = out[i, 0]
            poly = out
    rays = poly[:, 1:] - poly[:, :1]
    return .5*np.linalg.norm(np.cross(rays[:, :-1], rays[:, 1:]), axis=2).sum(axis=1)


def pad_contact(vertices, faces, transform, box):
    """Return the count, deepest point (mm) and interior surface area (mm虏)."""
    center, size = box
    points = ((vertices-transform[:3, 3]) @ transform[:3, :3] - center)*1000
    half = size.astype(float)*1000
    if np.any((points.min(axis=0) >= half) | (points.max(axis=0) <= -half)):
        return 0, 0., 0.
    tri = points[faces]
    tri = tri[((tri.min(axis=1) < half) & (tri.max(axis=1) > -half)).all(axis=1)]
    if not len(tri):
        return 0, 0., 0.
    depth = triangle_depth(tri, half)
    hit = depth > 1.e-7
    if not hit.any():
        return 0, 0., 0.
    area = clipped_areas(tri[hit], half)
    positive = area > 0
    return int(positive.sum()), float(depth[hit][positive].max(initial=0)), float(area.sum())


def edge_crosses_face(edges, other):
    """Strict segment/triangle intersections, ignoring coplanar and boundary contacts."""
    origin = other[:, 0]
    u, v = other[:, 1]-origin, other[:, 2]-origin
    hit = np.zeros(len(edges), dtype=bool)
    eps = 1.e-7

    def dot(a, b):
        return (a*b).sum(axis=1)

    for k in range(3):
        direction = edges[:, (k+1)%3]-edges[:, k]
        h = np.cross(direction, v)
        det = dot(u, h)
        inv = np.divide(1., det, out=np.zeros_like(det), where=np.abs(det) > 1.e-14)
        start = edges[:, k]-origin
        q = np.cross(start, u)
        x, y, t = inv*dot(start, h), inv*dot(direction, q), inv*dot(v, q)
        hit |= (x > eps) & (y > eps) & (x+y < 1-eps) & (t > eps) & (t < 1-eps)
    return hit


def crossing_pairs(points, faces):
    """Count unordered, nonadjacent crossing faces in a mesh with welded seams."""
    from scipy.spatial import cKDTree

    triangles = points[faces].astype(np.float64)
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    # Overlapping boxes have centers at most one maximum box width apart on each axis.
    centers = (lo+hi)*.5
    a, b = cKDTree(centers).query_pairs((hi-lo).max(), p=np.inf, output_type="ndarray").T
    overlap = ((lo[a] <= hi[b]) & (lo[b] <= hi[a])).all(axis=1)
    a, b = a[overlap], b[overlap]
    separate = ~(faces[a, :, None] == faces[b, None, :]).any(axis=(1, 2))
    first, second = triangles[a[separate]], triangles[b[separate]]
    return int(np.count_nonzero(edge_crosses_face(first, second) | edge_crosses_face(second, first)))


def finger_crossings(vertices, faces, transform, finger):
    """Count strict cloth/STL triangle crossings, independently of the distal box."""
    points = (vertices-transform[:3, 3]) @ transform[:3, :3]
    lo, hi = finger.min(axis=1), finger.max(axis=1)
    lower, upper = lo.min(axis=0), hi.max(axis=0)
    if np.any((points.min(axis=0) > upper) | (points.max(axis=0) < lower)):
        return 0
    cloth = points[faces]
    start, end = cloth.min(axis=1), cloth.max(axis=1)
    near = np.flatnonzero(((start <= upper) & (end >= lower)).all(axis=1))
    # Bound the temporary pair matrix even for a crumpled stack at the fingertip.
    count = 0
    for offset in range(0, len(near), 64):
        ids = near[offset:offset+64]
        mask = (start[ids, None, 0] <= hi[:, 0]) & (end[ids, None, 0] >= lo[:, 0])
        for axis in (1, 2):
            mask &= (start[ids, None, axis] <= hi[:, axis]) & (end[ids, None, axis] >= lo[:, axis])
        i, j = np.nonzero(mask)
        if len(i):
            a, b = cloth[ids[i]], finger[j]
            count += int(np.count_nonzero(edge_crosses_face(a, b) | edge_crosses_face(b, a)))
    return count


def finger_hull_pairs(vertices, faces, transform, hull):
    """Count garment triangles that enter the convex hull of one X5 link in metres."""
    points = (vertices-transform[:3, 3]) @ transform[:3, :3]
    lo, hi = hull.min_bound, hull.max_bound
    if np.any((points.min(axis=0) >= hi) | (points.max(axis=0) <= lo)):
        return 0
    tri = points[faces]
    tri = tri[((tri.min(axis=1) < hi) & (tri.max(axis=1) > lo)).all(axis=1)]
    normal, offset = hull.equations[:, :3], hull.equations[:, 3]
    count = 0
    for start in range(0, len(tri), 128):
        batch = tri[start:start+128]
        # Match the 1e-7 mm pad test. A tangent triangle does not enter the hull.
        distance = batch @ normal.T + offset + 1.e-10
        possible = (distance.min(axis=1) < 0).all(axis=1)
        inside = (distance.max(axis=2) < 0).any(axis=1)
        count += int(inside.sum())
        # A large triangle can cut through a finger with all three vertices outside.
        for idx in np.flatnonzero(possible & ~inside):
            poly = batch[idx]
            for plane in np.flatnonzero(distance[idx].max(axis=0) > 0):
                d = poly @ normal[plane] + offset[plane] + 1.e-10
                keep = d < 0
                if not keep.any():
                    break
                if keep.all():
                    continue
                clipped = []
                for i in range(len(poly)):
                    if keep[i-1] != keep[i]:
                        t = d[i-1] / (d[i-1]-d[i])
                        clipped.append(poly[i-1] + t*(poly[i]-poly[i-1]))
                    if keep[i]:
                        clipped.append(poly[i])
                poly = np.asarray(clipped)
            else:
                count += 1
    return count


def measure(vertices, faces, joints, rig, boxes, *, fingers=None, hulls=None):
    """Use the renderer's X5 forward kinematics and actual left/right encoder rows."""
    if (vertices.ndim != 3 or vertices.shape[2] != 3 or not vertices.size or
            joints.shape != (len(vertices), 16) or
            any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in (vertices, joints))):
        raise ValueError("Expected finite world vertices [T,N,3] and X5 joints [T,16]")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not faces.size or faces.dtype.kind not in "iu" or
            faces.min() < 0 or faces.max() >= vertices.shape[1]):
        raise ValueError("Invalid triangle indices")
    # UV seams duplicate vertices. Keep the reset mapping fixed for the entire rollout.
    _, ids, mapping = np.unique(vertices[0], axis=0, return_index=True, return_inverse=True)
    welded = mapping.ravel()[faces]
    rows = []
    for t, (points, encoders) in enumerate(zip(vertices, joints, strict=True)):
        q = dict(zip(JOINTS, encoders, strict=True))
        row = dict(frame=t, pairs=0, depth_mm=0., area_mm2=0.,
                   crossing_pairs=crossing_pairs(points[ids], welded))
        for name in PADS:
            transform = rig.fk(name, q)
            index = int(name[-1])
            count, depth, area = pad_contact(points, faces, transform, boxes[index])
            if fingers is not None:
                row[name+"_stl_pairs"] = finger_crossings(points, faces, transform, fingers[index])
            if hulls is not None:
                row[name+"_hull_pairs"] = finger_hull_pairs(points, faces, transform, hulls[index])
            row["pairs"] += count
            row["depth_mm"] = max(row["depth_mm"], depth)
            row["area_mm2"] += area
            row[name+"_pairs"] = count
            row[name+"_depth_mm"] = depth
            row[name+"_area_mm2"] = area
        if fingers is not None:
            row["finger_stl_pairs"] = sum(row[name+"_stl_pairs"] for name in PADS)
        if hulls is not None:
            row["finger_hull_pairs"] = sum(row[name+"_hull_pairs"] for name in PADS)
        rows.append(row)
    return rows


def summarize(rows):
    """Aggregate equally weighted frames, including reset and frames without contact."""
    areas = np.array([r["area_mm2"] for r in rows])
    surface = {}
    if "finger_stl_pairs" in rows[0]:
        surface = dict(frames_crossing_fingers=sum(r["finger_stl_pairs"] > 0 for r in rows),
                       finger_stl_pairs=sum(r["finger_stl_pairs"] for r in rows))
    if "finger_hull_pairs" in rows[0]:
        surface.update(frames_inside_hulls=sum(r["finger_hull_pairs"] > 0 for r in rows),
                       finger_hull_pairs=sum(r["finger_hull_pairs"] for r in rows))
    return dict(**surface, frames=len(rows), frames_inside=int((areas > 0).sum()),
                triangle_pad_pairs=sum(r["pairs"] for r in rows),
                frames_crossed=sum(r["crossing_pairs"] > 0 for r in rows),
                crossing_pairs=sum(r["crossing_pairs"] for r in rows),
                peak_depth_mm=max(r["depth_mm"] for r in rows),
                mean_area_mm2=float(areas.mean()), p95_area_mm2=float(np.percentile(areas, 95)),
                peak_area_mm2=float(areas.max()), peak_area_frame=int(areas.argmax()) if areas.any() else None,
                pad_mean_area_mm2={k: float(np.mean([r[k+"_area_mm2"] for r in rows])) for k in PADS})


def main():
    from port import Rig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", required=True, type=Path)
    parser.add_argument("--assets", type=Path, default=os.getenv("ROBODOJO_ASSETS"))
    parser.add_argument("--out", type=Path, help="New directory for contacts.csv and report.json")
    parser.add_argument("--finger-surfaces", action="store_true",
                        help="Also test the complete STL surfaces of both X5 fingers on each arm")
    parser.add_argument("--finger-hulls", action="store_true",
                        help="Also test convex hulls of the complete X5 finger meshes")
    args = parser.parse_args()
    if not args.assets:
        parser.error("Supply --assets or ROBODOJO_ASSETS for the X5 meshes")
    fingers = None
    if args.finger_surfaces:
        fingers = {i: finger_mesh(args.assets, i).astype(np.float64) for i in (7, 8)}
    hulls = None
    if args.finger_hulls:
        from scipy.spatial import ConvexHull
        meshes = fingers or {i: finger_mesh(args.assets, i) for i in (7, 8)}
        hulls = {i: ConvexHull(mesh.reshape(-1, 3)) for i, mesh in meshes.items()}
    with np.load(args.trajectory, allow_pickle=False) as trace:
        rows = measure(trace["vertices"], trace["faces"], trace["joints"],
                       Rig("robodojo-arx-x5"), pad_boxes(args.assets), fingers=fingers, hulls=hulls)
    report = json.dumps(summarize(rows), indent=2, allow_nan=False)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out/"contacts.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (args.out/"report.json").write_text(report+"\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
