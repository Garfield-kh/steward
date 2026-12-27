"""Sampled X5 finger-shell intrusion against sharp, oriented stacking cubes."""
import numpy as np

from check_fold_contact import JOINTS, PADS, finger_mesh, triangle_depth


def max_finger_depth_mm(motion, assets, rig):
    """Measure the deepest STL point inside any sharp cube, including reset but excluding substeps."""
    with np.load(motion, allow_pickle=False) as trace:
        joints, blocks = trace["joints"], trace["blocks"]
        n = len(trace["controls"]) + 1
    if n < 2 or len(joints) != n:
        raise ValueError("Expected a finite X5 language rollout with reset and one sample per action")
    return sampled_finger_depth_mm(joints, blocks, assets, rig, np.full((3, 3), .0175))


def sampled_finger_depth_mm(joints, blocks, assets, rig, half_extents):
    """Check all four finger meshes at the supplied ticks, using the USD half sizes in metres."""
    if (len(joints) == 0 or joints.shape != (len(joints), 16)
            or blocks.shape != (len(joints), 3, 4, 4) or half_extents.shape != (3, 3)
            or not all(np.isfinite(a).all() for a in (joints, blocks, half_extents))
            or np.any(half_extents <= 0)):
        raise ValueError("Expected finite X5 samples and positive block half extents")
    meshes = {i: finger_mesh(assets, i).astype(np.float64) for i in (7, 8)}
    peak = 0.
    for name in PADS:
        mesh = meshes[int(name[-1])]
        lo, hi = mesh.min(axis=(0, 1)), mesh.max(axis=(0, 1))
        finger = np.stack([rig.fk(name, dict(zip(JOINTS, q, strict=True))) for q in joints])
        for cube, half in zip(blocks.transpose(1, 0, 2, 3), half_extents, strict=True):
            inverse = cube[:, :3, :3].transpose(0, 2, 1)
            rotation = inverse @ finger[:, :3, :3]
            translation = (inverse @ (finger[:, :3, 3]-cube[:, :3, 3])[:, :, None])[:, :, 0]
            # Cull the entire link only if its transformed bounds miss the cube.
            center = rotation @ ((hi+lo)/2) + translation
            extents = abs(rotation) @ ((hi-lo)/2)
            for i in np.flatnonzero((abs(center) < extents + half).all(axis=1)):
                tri = mesh @ rotation[i].T + translation[i]
                near = ((tri.min(axis=1) < half) & (tri.max(axis=1) > -half)).all(axis=1)
                if near.any():
                    peak = max(peak, float(triangle_depth(tri[near], half).max()))
    return 1000*peak


def check_npu_stack(motion, assets, rig):
    """Apply the full-finger regression bound to the known-pose NPU language rollout."""
    depth = max_finger_depth_mm(motion, assets, rig)
    if depth > .15:
        raise AssertionError(f"X5 finger entered a language cube by {depth:.6f} mm (limit 0.15 mm)")
    return depth
