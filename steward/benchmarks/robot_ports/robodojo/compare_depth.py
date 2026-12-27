"""Measure optical depth and wrist motion against pinned RoboDojo X5 recordings.

Provide the official depth HDF5 and the original replay output folder. For
stack_blocks also pass the matching frozen --poses and choose --backend.
Only a contiguous run from reset with three complete views is comparable.
Add --assets for an independent gripper opening estimate from the recorded wrist depths.
"""
import argparse
import csv
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

import camera_check
import compare_demo_views as stack
import replay_fold as fold
import wrist_gap


def garment_pixels(jpeg, recording=fold.STARS):
    """Estimate the shirt and adjacent light trim in a head image."""
    import cv2

    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (480, 640, 3):
        raise ValueError("Expected a 640x480 head image")
    crop = np.s_[135:384, 145:498]
    b, g, r = cv2.split(image[crop].astype(np.int16))
    if recording in (fold.GREEN, fold.MINT):
        selected = ((g-r >= 10) & (g-b >= 6) & (g >= 45)).astype(np.uint8)
    else:
        if recording == fold.CHECKS:
            # The dark checks retain a blue tint even in shadow.
            blue = (b-r >= 12) & (b-g >= 6) & (b >= 45)
        else:
            blue = (b-r >= 28) & (g-r >= 12) & (b >= 142) & (b >= g)
        light = (b >= 202) & (g >= 187) & (b-r >= 5) & (g-r >= -2) & (b >= g-4)
        near = cv2.dilate(blue.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        selected = (blue | (light & (near != 0))).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(selected)
    result = np.zeros(image.shape[:2], dtype=bool)
    result[crop] = np.isin(labels, np.flatnonzero(stats[1:, 4] >= 200)+1)
    return result


class DepthErrors:
    """Accumulate pixel counts and integer absolute errors, without averaging frame means."""

    def __init__(self):
        self.pairs = self.common = self.union = self.signed = 0
        self.histogram = np.zeros(65536, dtype=np.int64)

    def add(self, reference, actual, region=None):
        """Exclude missing and saturated rays. Reject a view with no joint hit."""
        if any(array is None or array.dtype != np.uint16 or array.shape != (480, 640)
               for array in (reference, actual)):
            raise ValueError("Expected two 640x480 uint16 optical depths in millimetres")
        a = (reference != 0) & (reference != 65535)
        b = (actual != 0) & (actual != 65535)
        if region is not None:
            a &= region
            b &= region
        common = a & b
        delta = actual[common].astype(np.int32) - reference[common]
        if not delta.size:
            raise ValueError("No valid depth overlap")
        error = np.abs(delta)
        union = int(np.count_nonzero(a | b))
        self.pairs += 1
        self.common += delta.size
        self.union += union
        self.signed += int(delta.sum())
        hist = np.bincount(error)
        self.histogram[:len(hist)] += hist
        return dict(mae_mm=float(error.mean()), bias_mm=float(delta.mean()),
                    within_5mm=float((error <= 5).mean()), hits=delta.size, union=union)

    def summary(self):
        if not self.pairs:
            raise ValueError("No paired depth frames")
        counts = self.histogram.cumsum()
        return dict(pairs=self.pairs, hits=self.common, union=self.union,
                    hit_iou=self.common/self.union, mae_mm=float(self.histogram @ np.arange(65536))/self.common,
                    bias_mm=self.signed/self.common, p95_mm=int(counts.searchsorted(.95*self.common)),
                    within_1mm=int(counts[1])/self.common, within_5mm=int(counts[5])/self.common)


def head_projection(stream, poses, layout_path, expected_hash):
    """World Z in mm above the table equals the lens height plus optical depth times ray Z."""
    raw = layout_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError("Different fold layout")
    table = json.loads(raw)["Table"]
    recorded = stream["extrinsic_matrix"][:len(poses)] @ camera_check.USD_FROM_OPTICAL
    k = stream["intrinsic_matrix"][()]
    if (len(poses) == 0 or recorded.shape != (len(poses), 4, 4) or poses.shape != recorded.shape
            or not np.allclose(recorded, recorded[0], rtol=0., atol=1.e-6)
            or not np.allclose(poses, recorded, rtol=0., atol=1.e-6)
            or not np.allclose(table["default_ori"], [1, 0, 0, 0])
            or k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0):
        raise ValueError("Expected aligned fixed X5 head cameras and a horizontal table")
    plane = table["default_pos"][2] + .5 * table["scale"][2]
    y, x = np.mgrid[:480, :640]
    rays = np.stack((x+.5, y+.5, np.ones_like(x)), axis=-1) @ np.linalg.inv(k).T
    return 1000*(recorded[0, 2, 3]-plane), rays @ recorded[0, 2, :3]


def surface_row(projection, reference, actual, recorded_mask, rendered_mask):
    """Compare visible shirt heights on the same interior rays, excluding silhouette fringes."""
    import cv2

    origin, ray_z = projection
    both = cv2.erode((recorded_mask & rendered_mask).astype(np.uint8), np.ones((3, 3), np.uint8))
    hits = (both > 0) & (reference > 0) & (reference < 65535) & (actual > 0) & (actual < 65535)
    if hits.sum() < 100:
        raise ValueError("Insufficient shared shirt pixels")
    a = origin + ray_z[hits] * reference[hits]
    b = origin + ray_z[hits] * actual[hits]
    iou = np.count_nonzero(recorded_mask & rendered_mask) / np.count_nonzero(recorded_mask | rendered_mask)
    return dict(pixels=int(hits.sum()), mask_iou=iou, reference_p95_mm=float(np.percentile(a, 95)),
                simulated_p95_mm=float(np.percentile(b, 95)), height_mae_mm=float(np.abs(b-a).mean()),
                height_bias_mm=float((b-a).mean()))


def measure(h5, folder, frames, *, garment, projection=None, recording=fold.STARS):
    """Match the JPEG saved by each render before using the recording's depth."""
    import cv2

    if not frames or list(frames) != list(range(len(frames))):
        raise ValueError("Expected a contiguous sequence starting at reset")
    errors = {name: DepthErrors() for name in stack.CAMERAS}
    pooled, shirt = DepthErrors(), DepthErrors()
    rows, heights = [], []
    for t in frames:
        for name, camera in errors.items():
            stream = h5["vision/"+name]
            stem = f"{name}_{t}"
            jpeg = bytes(stream["colors"][t])
            if (folder/"reference"/(stem+".jpg")).read_bytes() != jpeg:
                raise ValueError(f"Reference RGB does not match the depth recording for {stem}")
            path = folder/"candidate"/(stem+"_mm.png") if garment else folder/"depth_mm"/(stem+".png")
            actual = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            reference = stream["approximate_depths"][t]
            row = camera.add(reference, actual)
            pooled.add(reference, actual)
            rows.append(dict(frame=t, camera=name, **row))
            if garment and name == "cam_head":
                mask = garment_pixels(jpeg, recording)
                roi = shirt.add(reference, actual, mask)
                if projection is not None:
                    rendered = garment_pixels((folder/"candidate"/(stem+".png")).read_bytes(), recording)
                    heights.append(dict(frame=t, **surface_row(projection, reference, actual, mask, rendered)))
                rows.append(dict(frame=t, camera="head_shirt_estimate", **roi))
    depths = dict(overall=pooled.summary(), cameras={name: item.summary() for name, item in errors.items()})
    if garment:
        depths["head_shirt_estimate"] = shirt.summary()
    if heights:
        depths["head_surface"] = dict(frames=heights, mean_frame_mae_mm=float(np.mean(
            [row["height_mae_mm"] for row in heights])))
    return depths, rows


def stack_motion(poses):
    """Use only verified transforms. The public archive has no measured joint arrays."""
    frames, cameras = stack.read_poses(poses)
    return dict(frames=frames, cameras=cameras, names=np.asarray(stack.NAMES))


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(demo, run, poses, backend, *, assets=None, fold_surface=False):
    """Use the identity of the recording and replay to select a paired experiment."""
    import h5py

    raw = (run/"report.json").read_bytes()
    report = json.loads(raw)
    digest = file_digest(demo)
    recording = fold.DEPTH_RECORDINGS.get(digest)
    garment = recording is not None
    if fold_surface and not garment:
        raise ValueError("The surface profile requires a fold_clothes recording")
    if garment:
        if poses is not None or backend != "npu" or fold.RECORDINGS.get(report["demo_sha256"]) != recording:
            raise ValueError("Expected a fold_clothes NPU replay and its own trajectory")
        folder, frames = run, report["samples"]
        if frames != list(range(report["transitions"]+1)) or not 0 < len(frames) <= recording.states:
            raise ValueError("Run replay_fold.py with --all-frames")
        trajectory = np.load(run/"trajectory.npz", allow_pickle=False)
    elif digest == stack.DEPTH_SHA256:
        if (poses is None or report["demo_sha256"] not in (stack.DEMO_SHA256, digest)
                or report["transforms_sha256"] != stack.POSE_SHA256
                or report["cameras_sha256"] != stack.CAMERA_SHA256):
            raise ValueError("Expected the synchronized stack_blocks poses and replay")
        trajectory = nullcontext(stack_motion(poses))
        folder, frames = run/backend, list(range(stack.STEPS))
        if set(report[backend]["frames"]) != {str(t) for t in frames}:
            raise ValueError("Run compare_demo_views.py for all frames")
    else:
        raise ValueError("Expected the pinned fold_clothes or stack_blocks depth recording")
    with trajectory as data, h5py.File(demo, "r") as h5:
        motion = camera_check.compare(h5, data, allow_prefix=garment)
        if motion["frames"] != len(frames):
            raise ValueError("Different trajectory and RGB-D lengths")
        projection = None
        if fold_surface:
            projection = head_projection(h5["vision/cam_head"], data["cameras"][:, 0],
                                         run/"layout.json", report["layout_sha256"])
        depth, rows = measure(h5, folder, frames, garment=garment, projection=projection, recording=recording)
        if assets is not None:
            motion["wrist_gap"], openings = wrist_gap.measure(h5, assets, data)
        else:
            openings = []
    return dict(depth_sha256=digest, replay_demo_sha256=report["demo_sha256"], backend=backend,
                replay_report_sha256=hashlib.sha256(raw).hexdigest(),
                trajectory_sha256=file_digest(run/"trajectory.npz" if garment else poses),
                motion=motion, depth=depth), rows, openings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("demo", "run", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--assets", type=Path, help="X5 assets for wrist_gap.csv and opening errors")
    parser.add_argument("--fold-surface", action="store_true", help="Estimate visible shirt heights in surface.csv")
    parser.add_argument("--backend", choices=("npu", "cpu"), default="npu")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    report, rows, openings = compare(args.demo, args.run, args.poses, args.backend, assets=args.assets,
                                     fold_surface=args.fold_surface)
    heights = report["depth"].get("head_surface", {}).get("frames", [])
    result = json.dumps(report, indent=2, allow_nan=False)
    args.out.mkdir(parents=True)
    for filename, values in (("depth.csv", rows), ("wrist_gap.csv", openings), ("surface.csv", heights)):
        if values:
            with (args.out/filename).open("w", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
    (args.out/"report.json").write_text(result+"\n", encoding="utf8")
    print(json.dumps(report["depth"]["overall"]))


if __name__ == "__main__":
    main()
