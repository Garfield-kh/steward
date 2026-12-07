"""Render sidecar for libero_port.py: the NPU renderer in its own Python, on a recompile of the episode's model.

LIBERO's official environment pins MuJoCo 2.3.7, and the NPU renderer's scene exporter needs MuJoCo 3. The port keeps
the official simulation and sends this process the episode's compiled XML once, then per frame the kinematic state
(qpos, mocap poses). This process recompiles the XML with its own MuJoCo, applies the state, runs mj_forward, and
renders with ``torch_render.mujoco.Renderer``. Physics and success stay in the official process.

Protocol on stdin/stdout: 8-byte little-endian length, then a pickled message.
  {"op": "init", "xml": str}                                              -> {"nq": int, "nmocap": int}
  {"op": "render", "qpos", "mocap_pos", "mocap_quat", "cam", "width", "height"} -> {"rgb": uint8 HxWx3, "depth": HxW m}, each as (bytes, dtype str, shape)
"""
import os
import pickle
import struct
import sys
import tempfile


def _read(f):
    head = f.read(8)
    if len(head) < 8:
        return None
    return pickle.loads(f.read(struct.unpack("<Q", head)[0]))


def _write(f, obj):
    raw = pickle.dumps(obj, protocol=4)
    f.write(struct.pack("<Q", len(raw)) + raw)
    f.flush()


def main():
    import mujoco
    import numpy as np
    from torch_render.mujoco import Renderer

    rin, rout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # library prints must not corrupt the reply stream
    m = d = None
    renderers = {}
    option = mujoco.MjvOption()
    # geom groups the benchmark's own renderer hides: robosuite hides group 0 (collision geoms; the default);
    # dm_control (VLABench) shows groups 0-2, so its port sets LB_SIDE_HIDE_GROUPS to ""
    for g in (x for x in os.environ.get("LB_SIDE_HIDE_GROUPS", "0").split(",") if x.strip()):
        option.geomgroup[int(g)] = 0
    while True:
        msg = _read(rin)
        if msg is None:
            return
        if msg["op"] == "init":
            with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as t:
                t.write(msg["xml"])
            m = mujoco.MjModel.from_xml_path(t.name)
            os.unlink(t.name)
            d = mujoco.MjData(m)
            _write(rout, {"nq": int(m.nq), "nmocap": int(m.nmocap), "mujoco": mujoco.__version__})
            continue
        d.qpos[:] = msg["qpos"]
        if m.nmocap:
            d.mocap_pos[:] = msg["mocap_pos"]
            d.mocap_quat[:] = msg["mocap_quat"]
        mujoco.mj_forward(m, d)
        key = (int(msg["width"]), int(msg["height"]))
        r = renderers.get(key)
        if r is None:
            r = renderers[key] = Renderer(m, height=key[1], width=key[0])
        r.update_scene(d, camera=msg["cam"], scene_option=option)
        r.disable_depth_rendering()
        rgb = np.asarray(r.render())
        r.enable_depth_rendering()
        depth = np.asarray(r.render())
        r.disable_depth_rendering()
        # arrays travel as (bytes, dtype, shape): a client under another numpy major cannot unpickle ndarrays
        _write(rout, {k: (np.ascontiguousarray(v).tobytes(), v.dtype.str, v.shape) for k, v in
                      (("rgb", rgb), ("depth", depth))})


if __name__ == "__main__":
    main()
