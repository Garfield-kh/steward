"""Surface drive and optional playback graph from the two X5 conveyor assets."""
import numpy as np


# The metadata-only CPU installation omits the conveyor USDZ. Both pinned
# variants author the same local surface speed before the playback graph runs.
SURFACE_SPEED = -.1
# Saved poses advance for 20 positioning ticks and 300 layout checks before rendering.
SETTLE_TICKS = 320


def speeds(stage):
    """Return local X velocities in m/s from the kinematic belt and its graph."""
    path = "/World/ConveyorTrack/"
    belt = stage.GetPrimAtPath(path + "Belt")
    graph = stage.GetPrimAtPath(path + "ConveyorBeltGraph")
    node = stage.GetPrimAtPath(path + "ConveyorBeltGraph/ConveyorNode")
    if not (belt and graph and node and belt.GetAttribute("physics:kinematicEnabled").Get()
            and belt.GetAttribute("physxSurfaceVelocity:surfaceVelocityEnabled").Get()
            and node.GetAttribute("inputs:curved").Get() is False):
        raise ValueError("Expected the straight X5 conveyor and its enabled surface drive")
    initial = belt.GetAttribute("physxSurfaceVelocity:surfaceVelocity").Get()
    direction = node.GetAttribute("inputs:direction").Get()
    velocity = graph.GetAttribute("graph:variable:Velocity").Get()
    if initial is None or direction is None or velocity is None:
        raise ValueError("Missing X5 conveyor velocity or direction")
    vectors = np.asarray([initial, np.asarray(direction) * velocity], dtype=float)
    if vectors.shape != (2, 3) or not np.isfinite(vectors).all() or np.any(vectors[:, 1:]):
        raise ValueError("Expected finite local X conveyor motion")
    return tuple(map(float, vectors[:, 0]))


def settle(model, data, speed, advance):
    """Settle loose bodies on the driven surface, leaving the X5 at reset."""
    import mujoco as mj

    qpos = data.qpos.copy()
    qvel = data.qvel.copy()
    joint = data.joint("belt")
    for _ in range(SETTLE_TICKS):
        joint.qpos[0] = 0.
        joint.qvel[0] = speed
        advance()
    if data.warning.number.any() or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise RuntimeError("Unstable X5 conveyor reset")
    # Preserve only free-body state. Trial time and controls start at zero.
    for j, kind in enumerate(model.jnt_type):
        if kind != mj.mjtJoint.mjJNT_FREE:
            pos, dof = model.jnt_qposadr[j], model.jnt_dofadr[j]
            data.qpos[pos], data.qvel[dof] = qpos[pos], qvel[dof]
    data.qacc_warmstart[:] = 0.
    data.time = 0.
    mj.mj_fwdPosition(model, data)
    mj.mj_fwdVelocity(model, data)
