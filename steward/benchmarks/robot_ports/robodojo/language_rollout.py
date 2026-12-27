"""Exercise the released X5 language layout 0/0 with known poses, without a policy or official score."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from port import Port, Rig, layout_file
from steward.ego.lite_port_motion import rotation


TASK = "stack_blocks_by_language"
BLOCKS = [f"block_{i}" for i in range(3)]
SNAPSHOTS = {0, 60, 80, 154, 261, 281, 339}


def language_actions(rig, blocks):
    """Yield 25 Hz arm and normalized gripper targets, left then right, in RoboDojo order."""
    blocks = sorted(blocks, key=lambda b: b["label"])
    home = rig.arm["home"]
    q = home.copy()
    grip = {"L": 1., "R": 1.}
    chains = rig.arm["chains"]
    top = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    for side, source, times in (("L", 1, (35, 15, 10, 8, 12, 16, 31, 19, 8, 18, 38)),
                                ("R", 2, (26, 15, 10, 8, 12, 16, 16, 18, 8, 17, 31))):
        orient = rotation(blocks[source]["default_ori"]) @ top
        base = np.array(rig.arm["mounts"][side]["p"])
        dx, dy = np.array(blocks[0]["default_pos"][:2]) - base[:2]
        axis = np.array([dy, -dx, 0]) / np.hypot(dx, dy)
        counts = iter(times)

        def move(values):
            n = next(counts)
            start = q.copy()
            for t in np.arange(1, n+1)/n:
                u = t*t*(3-2*t)
                for key, value in values.items():
                    q[key] = start[key] + u*(value-start[key])
                yield np.array([v for arm in "LR" for v in [*(q[k] for k in chains[arm]), grip[arm]]])

        def go(index, z, tilt=0, *, approach=False):
            target = np.array([*blocks[index]["default_pos"][:2], z])
            rotation = Rotation.from_rotvec(axis*np.deg2rad(tilt)).as_matrix() @ orient
            # Start on the near-zero joint5 branch, avoiding folded-wrist self contact.
            seed = q
            if approach and side == "L":
                seed = q | dict(zip(chains[side], [0., 2., 1.67, -1.21, 0., 0.]))
            joints, _ = rig.ik(side, seed, target, rotation)
            return move(joints)

        yield from go(source, .92, approach=True)
        yield from go(source, .83)
        yield from go(source, .785)
        grip[side] = .39
        yield from move({})
        yield from go(source, .83)
        yield from go(source, .925)
        # The left arm reaches across the centreline. Tilt towards the tower while extended.
        if side == "L":
            yield from go(0, .865, 7)
            yield from go(0, .822, 1)
        else:
            yield from go(0, .925)
            yield from go(0, .857)
        grip[side] = 1.
        yield from move({})
        if side == "L":
            yield from go(0, .865, 7)
        else:
            yield from go(0, .93)
        yield from move({k: home[k] for k in chains[side]})


def record(api, out):
    """Compare physical transforms with the composed USD stage and sample all three RGB-D cameras."""
    backend = api.backend
    stage = backend.application.context.get_stage()
    frames = np.stack([backend.engine.frames[key] for key in BLOCKS])
    for key, transform in zip(BLOCKS, frames, strict=True):
        prim = stage.GetPrimAtPath("/World/" + key)
        if prim.GetChild("visual").GetChild("model").GetTypeName() != "Mesh":
            raise ValueError(f"Missing composed mesh for {key}")
        np.testing.assert_allclose(np.asarray(prim.GetAttribute("xformOp:transform").Get()).T,
                                   transform, rtol=0., atol=2e-5)
    if backend.steps in SNAPSHOTS or backend.done:
        for name, (rgb, depth) in api.capture().items():
            if (rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or
                    depth.shape != (480, 640) or depth.dtype != np.uint16 or not depth.any()):
                raise ValueError(f"Invalid RGB-D at step {backend.steps} in {name}")
            stem = f"{name}_{backend.steps}"
            Image.fromarray(rgb).save(out / f"{stem}.png")
            Image.fromarray(depth).save(out / f"{stem}_mm.png")
    state = backend.state()
    return frames, [state[f"{s}_joint{j}"] for s in "LR" for j in range(1, 9)]


def rollout(backend, rig, path, out):
    api = Port(backend, rig.profile, out, TASK, 0, 0, hashlib.sha256(path.read_bytes()).hexdigest())
    saved = json.loads(path.read_bytes())
    controls = np.array(list(language_actions(rig, saved["Rigid"]["cube"])))
    samples = [record(api, out)]
    for row in controls:
        joints = {key: float(row[7*h+j]) for h, side in enumerate("LR")
                  for j, key in enumerate(rig.arm["chains"][side])}
        api.command(dict(joints=joints, gripper=dict(L=float(row[6]), R=float(row[13]))))
        samples.append(record(api, out))
        if backend.done:
            break
    blocks, joints = zip(*samples)
    np.savez(out / "motion.npz", controls=controls[:backend.steps], blocks=blocks, joints=joints)
    result = json.loads((out / "eval.json").read_bytes())
    print(result["instruction"], result["steps"], result["development_success"])
    if (not result["development_success"] or not result["done"] or result["limit"] != 400
            or result["steps"] != len(samples)-1 or result["official"] or result["success"]
            or result["leaderboard_eligible"]):
        raise RuntimeError("Expected a completed development stack only")
    if hasattr(backend, "evidence"):
        evidence = result["evidence"]
        if not (evidence["physics_steps"] == backend.steps*10
                and evidence["render_frames"] == 3*(len(SNAPSHOTS) + 1)
                and evidence["physics_device"] == evidence["render_device"] == "npu:0"):
            raise RuntimeError("Incomplete device evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["isaac-cpu", "isaac-npu"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assets = Path(os.environ["ROBODOJO_ASSETS"])
    path = layout_file(assets, TASK, 0, 0)
    args.out.mkdir(parents=True)
    rig = Rig("robodojo-arx-x5")
    if args.backend == "isaac-npu":
        from isaac_npu import IsaacNpu
        backend = IsaacNpu(rig.profile, assets, TASK, path)
    else:
        from isaac_cpu import IsaacCpu
        backend = IsaacCpu(rig.profile, assets, TASK, path, match_x5=True)
    try:
        rollout(backend, rig, path, args.out)
    finally:
        backend.close()
    if args.backend == "isaac-npu":
        from audit_stacking import check_npu_stack
        peak = check_npu_stack(args.out / "motion.npz", assets, rig)
        print(f"Peak sampled finger intrusion {peak:.6f} mm")


if __name__ == "__main__":
    main()
