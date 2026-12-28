"""Replay executed X5 controls against the corresponding observation at the next tick.

Use hybrid_reference.py on a machine with PyArrow first. Neither the control
traces nor their result flags establish GPU physics or provide block poses.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from check_dynamics import action_dict, sample
from hybrid_reference import RECORDS, REVISION, case


def read_record(path, layout, task="stack_blocks"):
    """Check the layout, controls, measured states and native success flags."""
    entry = case(task, layout)
    n = entry["steps"]
    with np.load(path, allow_pickle=False) as data:
        actions = np.asarray(data["actions"], dtype="<f8")
        states = np.asarray(data["states"], dtype="<f8")
        success = data["success"]
        if success.dtype.kind not in "bui" or not np.isin(success, [0, 1]).all():
            raise ValueError("Unexpected control record success flags")
        success = success.astype("u1")
    if (actions.shape != (n, 14) or states.shape != (n+1, 14) or success.shape != (n+1,)
            or hashlib.sha256(actions.tobytes()+states.tobytes()+success.tobytes()).hexdigest() != entry["arrays"]):
        raise ValueError(f"Unexpected control record for layout {layout}")
    return actions, states, bool(success[-1])


def errors(states, joints, openings, scale):
    """Compare arms in radians and optional gripper drive readbacks in mm."""
    n = len(joints)
    arms = states[1:n+1].reshape(n, 2, 7)[..., :6]
    delta = joints.reshape(n, 2, 8)[..., :6] - arms
    report = dict(arm_rms_rad=float(np.sqrt(np.mean(delta**2))),
                  arm_peak_rad=float(np.max(abs(delta))),
                  peak_step=int(np.argmax(abs(delta)) // 12 + 1))
    if openings is not None:
        targets = scale[0] + (scale[1]-scale[0]) * states[1:n+1, 6::7]
        report["drive_rms_mm"] = float(1000 * np.sqrt(np.mean((openings-targets)**2)))
    return report


def run(backend, actions, states, npu, scale, *, garment=False, capture=None):
    """Stop at the first terminal state and score only the executed prefix."""
    if backend.steps or backend.done:
        raise ValueError("Expected a fresh X5 episode")
    samples, openings = [], []
    if capture:
        capture.observe(backend, last=False)
    start = time.monotonic()
    for i, row in enumerate(actions, 1):
        backend.step(action_dict(row))
        if backend.steps != i:
            raise RuntimeError("Expected one control tick per action")
        if garment:
            engine = backend.engine
            q = backend.state()
            joints = np.array([q[f"{s}_joint{i}"] for s in "LR" for i in range(1, 9)])
            samples.append(dict(joints=joints,
                                vertices=engine.vertices.copy(), counts=np.array(engine.cloth.counts),
                                tools=np.stack([engine.frames[s+"_link6"] for s in "LR"])))
        else:
            samples.append(sample(backend))
        if capture:
            capture.observe(backend, last=backend.done or i == len(actions))
        if npu:
            openings.append(backend.engine.world.drive_openings())
        if backend.done:
            break
    elapsed = time.monotonic() - start
    trace = {k: np.stack([s[k] for s in samples]) for k in samples[0]}
    if npu:
        trace["openings"] = np.stack(openings)
    report = errors(states, trace["joints"], trace.get("openings"), scale)
    report.update(controls=len(samples), available=len(actions), seconds=elapsed,
                  development_success=bool(backend.success), done=bool(backend.done), official=False)
    if garment:
        report["violation"] = bool(backend.engine.goal.violation)
    else:
        report["stacked"] = bool(backend.success)
    if npu:
        from compare_isaac import validate_evidence
        report["device"] = backend.evidence()
        validate_evidence("isaac-npu", report["device"], len(samples),
                          len(capture.frames) if capture else 0, garment=garment)
    if capture:
        report["rgb"] = capture.finish()
    return report, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--task", choices=RECORDS, default="stack_blocks")
    parser.add_argument("--layout", type=int, choices=range(4), required=True)
    parser.add_argument("--video-root", type=Path, help="Local dataset root containing videos/")
    parser.add_argument("--overhead-irradiance", type=float,
                        help="Extra white light from world +Z in the NPU video comparison (default 0)")
    parser.add_argument("--every", type=int, help="RGB stride, default 1 when comparing video")
    parser.add_argument("--backend", choices=("isaac-cpu", "isaac-npu"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compress-table", action="store_true",
                        help="Experimental table-layer compression in the X5 cloth solver")
    args = parser.parse_args()
    garment = args.task == "fold_clothes"
    if args.compress_table and not garment:
        parser.error("--compress-table requires fold_clothes")
    if garment and args.backend != "isaac-npu":
        parser.error("fold_clothes requires isaac-npu")
    if args.every is not None and (not args.video_root or args.every < 1):
        parser.error("--every needs a positive stride and --video-root")
    if args.overhead_irradiance is not None:
        if args.backend != "isaac-npu" or not args.video_root:
            parser.error("--overhead-irradiance requires isaac-npu and --video-root")
        if not np.isfinite(args.overhead_irradiance) or args.overhead_irradiance < 0:
            parser.error("--overhead-irradiance must be finite and nonnegative")
    entry = case(args.task, args.layout)
    actions, states, recorded = read_record(args.record, args.layout, args.task)
    from port import Rig, layout_file
    assets = Path(os.environ["ROBODOJO_ASSETS"])
    rig = Rig("robodojo-arx-x5")
    profile = rig.profile
    path = layout_file(assets, args.task, 0, args.layout)
    args.out.mkdir(parents=True, exist_ok=False)
    npu = args.backend == "isaac-npu"
    with ExitStack() as stack:
        capture = None
        if args.video_root:
            from hybrid_video import VideoPairs
            capture = VideoPairs(args.video_root, entry, args.out, args.every or 1, profile, stack)
        if npu:
            from isaac_npu import IsaacNpu
            backend = IsaacNpu(profile, assets, args.task, path, compress_table=args.compress_table)
        else:
            from isaac_cpu import IsaacCpu
            backend = IsaacCpu(profile, assets, args.task, path, match_x5=True)
        stack.callback(backend.close)
        if args.overhead_irradiance is not None:
            backend.engine.view.shader.overhead_irradiance = args.overhead_irradiance
        report, trace = run(backend, actions, states, npu, profile["gripper"]["scale"],
                            garment=garment, capture=capture)
    if not garment:
        from audit_stacking import sampled_finger_depth_mm
        from physx_stack import block_mesh, block_path, cube_mesh, stack_blocks, stage_for

        blocks = stack_blocks(json.loads(path.read_bytes()), args.task)
        load = cube_mesh if args.task == "stack_blocks_by_language" else block_mesh
        extents = np.stack([load(stage_for(block_path(assets, b)))[1] for b in blocks])
        report["peak_finger_depth_mm"] = sampled_finger_depth_mm(
            trace["joints"], trace["blocks"], assets, rig, extents)
    report.update(backend=args.backend, match_x5=not npu, revision=REVISION, layout=args.layout,
                  episode=entry["episode"], recorded_success=recorded, task=args.task,
                  layout_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  available_success_step=len(actions) if recorded else None)
    np.savez_compressed(args.out / "trace.npz", **trace)
    summary = json.dumps(report, allow_nan=False, indent=2)
    (args.out / "report.json").write_text(summary+"\n")
    print(summary)


if __name__ == "__main__":
    main()
