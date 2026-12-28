"""Run the X5 garment pilot against five public fold_clothes recordings."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from check_dynamics import FIELDS, action_dict
from port import Port, Rig, layout_file
from replay_demo import rgb_errors


DEMO_SHA256 = "56604d1ae7142b2945baf4aa33e061d9f7f464383156d1d074c5f590bbc31cab"
DEPTH_SHA256 = "539dc148444be10d496da8d01a77640b0c9df1728816963e834f63c200dd9437"
CHECKS_DEPTH_SHA256 = "8df702a53dc25cc36d9db8ac4a498cdb1c468e961328f14a4d555dac70d61c9e"
GREEN_DEPTH_SHA256 = "2e5117d78775b6aec281e6bbf69527e9153b47bdeee68c5c9ca3c47ed3aef620"
STRIPES_DEPTH_SHA256 = "4110f4f6583d98c7cd7e15843a3e794b6b9072a84fb3a6c9b0b57d0486b03e1e"
MINT_DEPTH_SHA256 = "4d9273543f66d1bc3aba09f15a8cb1d1015919c5383551ab90c0598125d514b6"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
SAMPLES = (0, 41, 47, 70, 90, 153, 176, 196, 239, 255, 264, 285)


@dataclass(frozen=True)
class Recording:
    """Fixed reset estimate for an X5 recording. Quaternions are scalar first."""
    episode: str
    states: int
    template: int
    shirt: int
    xy: tuple[float, float]
    orientation: tuple[float, float, float, float]
    material: str


STARS = Recording("0000002", 306, 1, 4, (.0093459, -.12748435),
                  (.9935537135334741, .018865264532844945, .0031167809751683397, -.11173811254134319),
                  "ChristmasTreeOrnament003")
CHECKS = Recording("0000000", 300, 0, 9, (-.01201339512489376, -.11290451632045248),
                   (.9972949047359535, .021645628558481872, .0015242593117456664, .07022831612365522),
                   "SolarPanel004")
GREEN = Recording("0000001", 302, 0, 9, (-.015877344026332535, -.09266199925489982),
                  (.9974980318039378, .021650037297604976, .0014603037880947167, .06728164642106439),
                  "PaintedPlaster003")
STRIPES = Recording("0000003", 300, 0, 9, (.007580543629950868, -.09755083811704478),
                    (.9990846140440167, .021684473019359038, .0008001449955478367, .03686566666123166),
                    "ChristmasTreeOrnament003")
MINT = Recording("0000004", 302, 1, 4, (.011482401343255122, -.11794104372811207),
                 (.9827007445229837, .01712467034806027, .008506362031541615, .1842108416582268),
                 "PaintedPlaster003")
DEPTH_RECORDINGS = {
    DEPTH_SHA256: STARS, CHECKS_DEPTH_SHA256: CHECKS,
    GREEN_DEPTH_SHA256: GREEN, STRIPES_DEPTH_SHA256: STRIPES,
    MINT_DEPTH_SHA256: MINT,
}
RECORDINGS = {**DEPTH_RECORDINGS, DEMO_SHA256: STARS}


def fitted_layout(assets, recording=STARS):
    """Copy a matching shirt template and apply the pose and material estimated at reset."""
    layout = json.loads(layout_file(assets, "fold_clothes", 0, recording.template).read_bytes())
    item, = layout["Garment"]["Top_Long"]
    if item["category_idx"] != recording.shirt:
        raise ValueError(f"Expected Top_Long/{recording.shirt:05d} at seed 0, layout {recording.template}")
    item["default_pos"][:2] = recording.xy
    item["default_ori"] = list(recording.orientation)
    item["visual"]["visual_usd_path"] = f"$Robodojo_ASSETS/Material/Garment/train/{recording.material}_1K_JPG.usd"
    return layout


def targets(h5, recording=STARS):
    """The recording contains next-state targets, not independent actuator inputs."""
    def rows(group):
        return np.concatenate([h5[group+"/"+key+"s"][:] for key in FIELDS], axis=1)

    actions, states = rows("action"), rows("state")
    if (h5["additional_info/frequency"][()] != 25 or actions.shape != (recording.states, 14)
            or states.shape != actions.shape or not np.array_equal(actions[:-1], states[1:])):
        raise ValueError(f"Expected {recording.states-1} aligned X5 transitions at 25 Hz")
    return actions[:-1]


def run(backend, profile, h5, out, all_frames, *, demo_sha256):
    from PIL import Image

    layout_hash = hashlib.sha256((out/"layout.json").read_bytes()).hexdigest()
    recording = RECORDINGS[demo_sha256]
    port = Port(backend, profile, out, "fold_clothes", None, f"fitted-demo-{recording.episode}", layout_hash)
    targets_25hz = targets(h5, recording)
    views = backend.engine.view
    records, captures, times = [], [], []
    names = ("L_link6", "R_link6")
    for t in range(len(targets_25hz)+1):
        if t:
            action = action_dict(targets_25hz[t-1])
            joints, gripper = {}, {}
            for side, tag in zip("LR", ("left", "right"), strict=True):
                joints.update(zip(port.arm["chains"][side], action[tag+"_arm_joint_state"], strict=True))
                gripper[side] = action[tag+"_ee_joint_state"][0]
            port.command(dict(joints=joints, gripper=gripper))
        cameras = np.stack([backend.camera(name) for name in CAMERAS])
        flanges = np.stack([backend.engine.frames[name] for name in names])
        records.append((backend.engine.vertices.copy(), list(backend.state().values()),
                        backend.engine.cloth.counts, backend.success, cameras, flanges))
        if all_frames or t in SAMPLES or t == len(targets_25hz) or backend.done:
            start = time.perf_counter()
            # Use the recorded intrinsics. Both wrist poses come from this run's X5 solver.
            images = {name: views.render(name, K=h5[f"vision/{name}/intrinsic_matrix"][()],
                                        world_from_optical=cameras[i]) for i, name in enumerate(CAMERAS)}
            times.append(time.perf_counter()-start)
            for name, (rgb, mm) in images.items():
                (out/"reference"/f"{name}_{t}.jpg").write_bytes(bytes(h5[f"vision/{name}/colors"][t]))
                Image.fromarray(rgb).save(out/"candidate"/f"{name}_{t}.png")
                Image.fromarray(mm).save(out/"candidate"/f"{name}_{t}_mm.png")
            captures.append(t)
        if backend.done:
            break
    port.dump()
    vertices, joints, counts, success, cameras, flanges = zip(*records, strict=True)
    np.savez(out/"trajectory.npz", vertices=vertices, faces=views.mesh.faces, joints=joints,
             counts=counts, success=success, fps=25, cameras=cameras, frames=flanges, names=names)
    evidence = backend.evidence()
    if (evidence["physics_steps"] != 10*(len(records)-1)
            or evidence["cloth"]["microsteps"] != 20*(len(records)-1+20)
            or evidence["render_frames"] != len(captures)*3):
        raise RuntimeError("Unexpected X5, garment or camera sample count")
    return dict(demo_sha256=demo_sha256, layout_sha256=layout_hash, transitions=backend.steps,
                available_transitions=len(targets_25hz), paired_states=len(captures),
                violation=bool(backend.engine.goal.violation), terminal=bool(backend.done),
                development_success=bool(backend.success), official=False, device=evidence,
                samples=captures, readback_seconds=times, rgb=rgb_errors(out, captures, port.camera_ids))


def main():
    import h5py
    from isaac_npu import IsaacNpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--all-frames", action="store_true")
    parser.add_argument("--compress-table", action="store_true",
                        help="Experimental table-layer compression in the X5 cloth solver")
    args = parser.parse_args()
    with args.demo.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest not in RECORDINGS:
        parser.error("Expected X5 fold_clothes 0000000–0000004 (ec97165 RGB-D) or 0000002 (7289160 RGB)")
    args.out.mkdir(parents=True)
    for folder in ("reference", "candidate"):
        (args.out/folder).mkdir()
    path = args.out/"layout.json"
    path.write_text(json.dumps(fitted_layout(args.assets, RECORDINGS[digest]), indent=2)+"\n", encoding="utf8")
    profile = Rig("robodojo-arx-x5").profile
    with h5py.File(args.demo, "r") as h5:
        backend = IsaacNpu(profile, args.assets, "fold_clothes", path, compress_table=args.compress_table)
        try:
            report = run(backend, profile, h5, args.out, args.all_frames, demo_sha256=digest)
        finally:
            backend.close()
    (args.out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(report["rgb"]["overall"]))


if __name__ == "__main__":
    main()
