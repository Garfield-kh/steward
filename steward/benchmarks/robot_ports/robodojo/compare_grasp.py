"""Report matched X5 hand-frames from replay_fold.py and the five RGB-D demonstrations.

Pass --assets <RoboDojo Assets> and repeat --pair <HDF5> <replay directory>.
A hand-frame is one hand at one state index, starting at reset. Heights use
the nominal tip midpoint in link6, independent of finger travel. Bias is
NPU minus recording. Lag checks compare NPU[t] against recording[t+lag]
on the same interior frames and never change the reported pairing.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import camera_check
import replay_fold as fold
import wrist_gap
from check_fold_contact import pad_boxes


def tip_point(assets):
    """Midpoint of the two distal box end faces at zero travel, in link6 metres."""
    rig = fold.Rig("robodojo-arx-x5")
    root = np.linalg.inv(rig.fk("L_link6", {}))
    points = []
    for i, (centre, half) in pad_boxes(assets).items():
        link = root @ rig.fk(f"L_link{i}", {})
        points.append(link @ np.r_[centre+[half[0], 0, 0], 1.])
    return np.mean(points, axis=0)


def lags(sim, ref):
    n = len(sim)
    return [float(abs(sim[1:-1]-ref[1+k:n-1+k]).mean()) for k in (-1, 0, 1)]


def sample(h5, run, assets, recording, data, report):
    fold.targets(h5, recording)  # All 14 action[t] values must equal state[t+1].
    n = len(data["frames"])
    if (n < 3 or report["transitions"] != n-1 or report["device"]["physics_steps"] != 10*(n-1)
            or report["device"]["physics_device"] != "npu:0" or report["samples"][0] != 0):
        raise ValueError("Expected a replay_fold NPU trajectory starting at reset")
    camera_check.compare(h5, data, allow_prefix=True)
    raw = (run/"layout.json").read_bytes()
    table = json.loads(raw)["Table"]
    if (hashlib.sha256(raw).hexdigest() != report["layout_sha256"]
            or not np.allclose(table["default_ori"], [1, 0, 0, 0])):
        raise ValueError("Expected the matching horizontal table layout")
    plane = table["default_pos"][2]+table["scale"][2]/2
    tip = tip_point(assets)
    names = data["names"].tolist()
    sim = data["frames"][:, [names.index(s+"_link6") for s in "LR"]]
    ref = camera_check._flanges(np.stack([h5[f"state/{s}_ee_poses"][:n] for s in camera_check.SIDES], 1))
    heights = np.stack([1000*(pose[:, :, 2] @ tip - plane) for pose in (ref, sim)], axis=-1)
    near = heights[heights[..., 0] <= 8.]
    cams = np.stack([h5[f"vision/{w}/extrinsic_matrix"][:n] for w in camera_check.WRISTS], 1)
    expected = ref @ (np.linalg.inv(ref[0]) @ cams[0])
    mount = camera_check._pose_errors(expected, cams)[0]
    details = dict(episode=recording.episode, paired_states=n, near=len(near),
                   max_recorded_mount_drift_mm=float(mount.max()),
                   flange_mean_mm_by_lag=[float(np.linalg.norm(
                       sim[1:-1, :, :3, 3]-ref[1+k:n-1+k, :, :3, 3], axis=-1).mean()*1000)
                       for k in (-1, 0, 1)])
    try:
        _, rows = wrist_gap.measure(h5, assets, data)
    except ValueError as exc:
        if "Unstable finger " not in str(exc):
            raise
        details.update(closed=None, excluded_wrist_recording=str(exc))
        return details, near, np.empty((0, 2))
    gaps = np.array([[r["gap_mm"], r["sim_gap_mm"]] for r in rows]).reshape(n, 2, 2)
    closed = gaps[(data["counts"] > 0) & (gaps[..., 1] <= 2.)]
    details.update(closed=len(closed), gap_mae_mm_by_lag=lags(gaps[..., 1], gaps[..., 0]))
    return details, near, closed


def summary(pairs):
    """Pool selected hands without averaging across episodes first."""
    if not len(pairs):
        raise ValueError("No eligible hand-frames")
    ref, sim = pairs.T
    return dict(hand_frames=len(ref), recorded_median_mm=float(np.median(ref)),
                recorded_p95_mm=float(np.percentile(ref, 95)), npu_median_mm=float(np.median(sim)),
                median_bias_mm=float(np.median(sim-ref)), mae_mm=float(abs(sim-ref).mean()))


def main():
    import h5py

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--pair", type=Path, nargs=2, action="append", required=True, metavar=("HDF5", "RUN"))
    args = parser.parse_args()
    results = {}
    for demo, run in args.pair:
        report = json.loads((run/"report.json").read_bytes())
        with demo.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha not in fold.DEPTH_RECORDINGS or sha in results or sha != report["demo_sha256"]:
            raise ValueError("Expected distinct matching X5 fold_clothes RGB-D recordings")
        with h5py.File(demo, "r") as h5, np.load(run/"trajectory.npz", allow_pickle=False) as data:
            results[sha] = sample(h5, run, args.assets, fold.DEPTH_RECORDINGS[sha], data, report)
    details, near, closed = zip(*results.values())
    print(json.dumps(dict(lags=[-1, 0, 1], recordings=details, near_tip=summary(np.concatenate(near)),
                          loaded_gap=summary(np.concatenate(closed))), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
