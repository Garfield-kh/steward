"""Render sidecar for MuJoCo robot ports: runs an isolated renderer on a recompile of the episode's model.

Some benchmark environments pin MuJoCo 2.3.7 or a different NumPy major version than the NPU/PyTorch renderer.
The port keeps the official simulation and sends this process the episode's compiled XML once, then per frame the
kinematic state (``qpos``, ``mocap_pos``, ``mocap_quat``). This process recompiles the XML with its own MuJoCo,
applies the state, runs ``mj_forward``, and renders RGB + metric depth. Physics and success stay in the official
process.

Modes (``--mode``):
  - ``npu_tex``      : ``steward_npu.renderer_tex.TexNpuRenderer`` (unlit textured clay + metric depth on NPU).
  - ``tex_lit``      : PyTorch lit rasterizer from ``common/lib/torch_render/core`` (Gouraud Blinn-Phong lights,
                       shadows, textures, reflections, transparency, and metric depth on NPU, CUDA GPU, or CPU).
  - ``torch_render`` : ``torch_render.mujoco.Renderer`` with fallback to ``TexNpuRenderer`` (default).

Environment variables:
  - ``LB_SIDE_HIDE_GROUPS``       : comma-separated geom groups to hide (default ``"0"``).
  - ``LB_SIDE_HIDE_SITES``        : ``1``/``true``/``yes`` to hide all site groups.
  - ``ASCENDSIM_COMMON_LIB``      : path to ``common/lib`` containing ``torch_render/core`` (or set ``PYTHONPATH``).
  - ``STEWARD_TEX_LIT_DEVICE``    : optional device override for ``tex_lit`` (``npu`` / ``cuda`` / ``cpu``).
  - ``STEWARD_TEX_LIT_AA``        : ``1``/``true``/``yes`` to enable 4x MSAA in ``tex_lit`` (default 1-spp).
  - ``STEWARD_TEX_LIT_CULL``      : back-face culling sign in ``tex_lit`` (default ``"1.0"``).
  - ``STEWARD_TEX_LIT_SHADOW_SIZE``: optional shadow map resolution override in ``tex_lit``.

Protocol on stdin/stdout: 8-byte little-endian length, then a pickled message.
  {"op": "init", "xml": str}                                                       -> {"nq", "nmocap", "mujoco", "mode"}
  {"op": "render", "qpos", "mocap_pos", "mocap_quat", "cam", "width", "height"}   -> {"rgb", "depth"} as (bytes, dtype, shape)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import struct
import sys
import tempfile
import traceback


def _read(f):
    head = f.read(8)
    if len(head) < 8:
        return None
    return pickle.loads(f.read(struct.unpack("<Q", head)[0]))


def _write(f, obj):
    raw = pickle.dumps(obj, protocol=4)
    f.write(struct.pack("<Q", len(raw)) + raw)
    f.flush()


def _ensure_steward_npu_path() -> None:
    """Walk up from this file to locate ``steward/npu/src`` if ``steward_npu`` is not already on ``sys.path``."""
    try:
        __import__("steward_npu")
        return
    except ImportError:
        pass
    cur = os.path.dirname(os.path.abspath(__file__))
    while True:
        for rel in (("steward", "npu", "src"), ("npu", "src")):
            cand = os.path.join(cur, *rel)
            if os.path.isdir(os.path.join(cand, "steward_npu")):
                if cand not in sys.path:
                    sys.path.insert(0, cand)
                return
        parent = os.path.dirname(cur)
        if parent == cur:
            return
        cur = parent


def _ensure_ascendsim_lib_paths() -> None:
    """Add ``common/lib`` subdirectories from ``ASCENDSIM_COMMON_LIB`` / ``ASCENDSIM_LIB`` if provided."""
    lib_root = (os.environ.get("ASCENDSIM_COMMON_LIB") or os.environ.get("ASCENDSIM_LIB") or "").strip()
    if not lib_root:
        return
    if os.path.isdir(os.path.join(lib_root, "common", "lib")):
        lib_root = os.path.join(lib_root, "common", "lib")
    os.environ.setdefault("ASCENDSIM_LIB", lib_root)
    for rel in ("torch_render/core", "bench_full", "bench_probe", "raster_cpu", "raster_torch"):
        sub = os.path.join(lib_root, rel)
        if os.path.isdir(sub) and sub not in sys.path:
            sys.path.insert(0, sub)


def _load_mj_renderer_cls(mode: str):
    if mode == "npu_tex":
        _ensure_steward_npu_path()
        from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer

        return TexNpuRenderer
    if mode == "torch_render":
        try:
            from torch_render.mujoco import Renderer

            return Renderer
        except ImportError:
            _ensure_steward_npu_path()
            from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer

            return TexNpuRenderer
    raise ValueError(f"unsupported renderer class mode: {mode!r}")


_TEX_LIT_RUNTIME = None


def _init_tex_lit_runtime():
    """Import PyTorch and the ``torch_render/core`` lit rasterizer once per sidecar process."""
    global _TEX_LIT_RUNTIME
    if _TEX_LIT_RUNTIME is not None:
        return _TEX_LIT_RUNTIME

    if os.environ.get("NPU_DEVICE", "").isdecimal() and not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = os.environ["NPU_DEVICE"]

    _ensure_ascendsim_lib_paths()
    import torch

    req_dev = os.environ.get("STEWARD_TEX_LIT_DEVICE", "").strip().lower()
    if req_dev:
        if req_dev.startswith("npu"):
            import torch_npu  # noqa: F401

            torch.npu.set_device(0)
        dev = req_dev
    else:
        dev = None
        try:
            import torch_npu  # noqa: F401

            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.set_device(0)
                frac = os.environ.get("STEWARD_NPU_TEX_MEMORY_FRACTION", "").strip()
                if frac:
                    torch.npu.set_per_process_memory_fraction(float(frac), 0)
                dev = "npu:0"
        except Exception:  # noqa: BLE001
            dev = None
        if dev is None:
            dev = "cuda" if torch.cuda.is_available() else "cpu"

    dev_type = torch.device(dev).type
    gdt = torch.float32 if dev_type == "npu" else torch.float64

    try:
        import mjx_dump as MX
        import mujoco_cull_exempt as CE
        import mujoco_export as TE
        import mujoco_glfast as GF
        import mujoco_glfast_lb4 as GFL4
        import mujoco_glfixed as GLF
        import mujoco_glfixed_fast as GFF
        import mujoco_glfixed_lb as GLB
        import mujoco_glplane as GPL
        import mujoco_glrefl as GRF
        import mujoco_glreflect as GR
        import mujoco_lit_torch_amv as LT
        import mujoco_tex_torch as TT
        import rast_torch5 as RT5
    except ImportError as exc:
        raise RuntimeError(
            "tex_lit requires torch_render/core modules from common/lib; "
            "set ASCENDSIM_COMMON_LIB or PYTHONPATH to include common/lib"
        ) from exc

    GPL.install()
    CE.install()

    if dev_type == "npu":
        for mod in (GLF, GF, GFF, GFL4, GRF, GR, LT):
            mod.f64 = torch.float32

    depth_capture = {"active": False, "zb": None}
    orig_vis_ms = GFF.vis_ms

    def _vis_ms_wrapper(*args, **kwargs):
        if dev_type == "npu":
            if "dtype" in kwargs:
                if kwargs["dtype"] == torch.float64:
                    kwargs["dtype"] = torch.float32
            elif len(args) >= 13:
                args = list(args)
                if args[12] == torch.float64:
                    args[12] = torch.float32
                args = tuple(args)
            else:
                kwargs["dtype"] = torch.float32
        zb, ti = orig_vis_ms(*args, **kwargs)
        need_tid = kwargs.get("need_tid", args[14] if len(args) >= 15 else True)
        if depth_capture["active"] and need_tid and depth_capture["zb"] is None:
            depth_capture["zb"] = zb
        return zb, ti

    GFF.vis_ms = _vis_ms_wrapper

    _TEX_LIT_RUNTIME = {
        "torch": torch,
        "dev": dev,
        "dev_type": dev_type,
        "gdt": gdt,
        "MX": MX,
        "TE": TE,
        "RT5": RT5,
        "TT": TT,
        "LT": LT,
        "GLF": GLF,
        "GLB": GLB,
        "GPL": GPL,
        "GFF": GFF,
        "GFL4": GFL4,
        "CE": CE,
        "depth_capture": depth_capture,
    }
    return _TEX_LIT_RUNTIME


class _TexLitBackend:
    """Live MuJoCo scene renderer using the PyTorch lit rasterizer (RGB + metric depth)."""

    def __init__(self, model, option):
        self.rt = _init_tex_lit_runtime()
        self.m = model
        self.option = option
        self._ready = False
        self.aux = None
        self.pk = None
        self.tp = None
        self.L = None
        self.env = None
        self.exempt = None
        self.st = {}
        self.mst = {}
        self.cull = float(os.environ.get("STEWARD_TEX_LIT_CULL", "1.0"))
        use_aa = os.environ.get("STEWARD_TEX_LIT_AA", "0").strip().lower() in ("1", "true", "yes")
        self.pattern = self.rt["GLF"].MSAA4_FLIPY if use_aa else ((0.5, 0.5),)
        shadow_env = os.environ.get("STEWARD_TEX_LIT_SHADOW_SIZE", "").strip()
        self.shadow_size = int(shadow_env) if shadow_env else None

    def _build_scene(self, data) -> None:
        import mujoco
        import numpy as np

        rt = self.rt
        torch, dev, dev_type, gdt = rt["torch"], rt["dev"], rt["dev_type"], rt["gdt"]
        MX, TE, TT, LT = rt["MX"], rt["TE"], rt["TT"], rt["LT"]
        GLF, GLB, GPL = rt["GLF"], rt["GLB"], rt["GPL"]

        mc = copy.deepcopy(self.m)
        vopt = mujoco.MjvOption()
        vopt.geomgroup[:] = self.option.geomgroup
        vopt.sitegroup[:] = self.option.sitegroup
        MX.hide_invisible(mc, vopt)
        pack, _pinfo, aux = MX.build_pack(mc, vopt)
        tex, _ = TE.build_texpack(mc, vopt, pack)
        tex["lights"] = np.array(json.dumps(TE.export_lights(mc, data)))
        gp_np = GLF.export_glprims(mc, pack)
        pl_np = GPL.export_planes(mc, {"tri_geom": pack["tri_geom"]})

        with tempfile.TemporaryDirectory(prefix="steward_texlit_") as td:
            tpath = os.path.join(td, "texpack.npz")
            gpath = os.path.join(td, "glprims.npz")
            ppath = os.path.join(td, "glplane.npz")
            TE.save_texpack(tpath, tex)
            GLF.save_glprims(gpath, gp_np)
            np.savez(ppath, **pl_np)
            tp = TT.load_texpack(tpath, dev)
            tp["lights_json"] = json.loads(str(tex["lights"]))
            L, env = LT.parse_lights(tp, dev)
            gp = GLF.load_glprims(gpath, dev, len(pack["F"]))
            GPL.load_planes(ppath, gp, dev)

        if self.shadow_size is not None:
            gp["quality"]["shadowsize"] = self.shadow_size
        if dev_type == "npu":
            for k, v in list(gp.items()):
                if torch.is_tensor(v) and v.dtype == torch.float64:
                    gp[k] = v.to(torch.float32)

        def _t(x, dt=torch.float32):
            return torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=dev)

        pk = {
            "V": _t(pack["V"], gdt),
            "F": _t(pack["F"], torch.long),
            "vobj": _t(pack["vobj"], torch.long),
            "tobj": _t(pack["tri_obj"], torch.long),
            "ta": _t(pack["tri_albedo"], torch.float32),
            "nent": len(pack["ent_cls"]),
            "tris": len(pack["F"]),
            "near": float(pack["near"]),
            "tri_geom": pack["tri_geom"],
            "gp": gp,
        }
        pk["oi"] = torch.arange(pk["nent"], device=dev)

        GLF.gl_mesh_normals(tp, pk, pk["gp"])
        if dev_type == "npu":
            tp["n_gl"] = torch.nan_to_num(tp["n_gl"], nan=0.0, posinf=0.0, neginf=0.0)
        pk["ntrans"] = GLB.prep_alpha(tp, pk)

        self.aux = aux
        self.pk = pk
        self.tp = tp
        self.L = L
        self.env = env
        self.exempt = tp["rgba"][:, 3] < 0.995
        self._ready = True

    def _poses(self, data):
        import numpy as np

        rt = self.rt
        eb = self.aux["ent_bodies"]
        p7 = rt["MX"].mat2pose7(
            np.asarray(data.xmat[eb], dtype=np.float64).reshape(-1, 3, 3),
            np.asarray(data.xpos[eb], dtype=np.float64),
        )
        mats = rt["MX"].pose7_to_mat(p7)
        return rt["torch"].as_tensor(np.ascontiguousarray(mats), dtype=rt["gdt"], device=rt["dev"])

    def _cam(self, data, cam, height: int, width: int):
        import mujoco
        import numpy as np

        if isinstance(cam, (int, np.integer)):
            cid = int(cam)
        else:
            cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, str(cam))
        if cid < 0 or cid >= self.m.ncam:
            raise KeyError(f"unknown camera {cam!r}")
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.asarray(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
        T[:3, 3] = np.asarray(data.cam_xpos[cid], dtype=np.float64)
        Twc = T @ np.diag([1.0, -1.0, -1.0, 1.0])
        fy = 0.5 * height / np.tan(np.deg2rad(float(self.m.cam_fovy[cid])) / 2.0)
        K = (float(fy), float(fy), width / 2.0, height / 2.0)
        return self.rt["torch"].as_tensor(Twc, dtype=self.rt["gdt"], device=self.rt["dev"]), K

    def render(self, data, cam, width: int, height: int):
        import numpy as np

        if not self._ready:
            self._build_scene(data)

        rt = self.rt
        torch, dev_type, gdt = rt["torch"], rt["dev_type"], rt["gdt"]
        cap = rt["depth_capture"]
        rt["CE"].set_exempt(self.exempt)
        poses = self._poses(data)
        Twc, K = self._cam(data, cam, height, width)

        cap["zb"] = None
        cap["active"] = True
        try:
            with torch.no_grad():
                sh = rt["GFL4"].render_lit_fast_lb4(
                    rt["RT5"],
                    rt["TT"],
                    self.tp,
                    self.pk["gp"],
                    self.L,
                    self.env,
                    self.pk,
                    poses,
                    Twc,
                    K,
                    height,
                    width,
                    pattern=self.pattern,
                    cull=self.cull,
                    state=self.st,
                    mstate=self.mst,
                    static_ent=None,
                    vdt=gdt,
                )
                rgb_t = torch.round(sh["lit"].clamp(0.0, 1.0) * 255.0).to(torch.uint8)
                zb = cap["zb"]
                far = float(self.m.vis.map.zfar) * float(self.m.stat.extent)
                if zb is not None:
                    z = zb[0].view(height, width) if zb.shape[0] == 1 else zb.amin(0).view(height, width)
                    depth_t = torch.where(torch.isfinite(z), z, torch.full_like(z, far)).to(torch.float32)
                else:
                    depth_t = torch.full((height, width), far, dtype=torch.float32, device=rgb_t.device)
                rgb = np.ascontiguousarray(rgb_t.cpu().numpy(), dtype=np.uint8)
                depth = np.ascontiguousarray(depth_t.cpu().numpy(), dtype=np.float32)
                if dev_type == "cuda":
                    torch.cuda.synchronize()
                elif dev_type == "npu":
                    torch.npu.synchronize()
        finally:
            cap["active"] = False
            cap["zb"] = None

        return rgb, depth


def main():
    ap = argparse.ArgumentParser(description="Isolated render sidecar for MuJoCo robot ports.")
    ap.add_argument("--mode", default="torch_render", choices=("npu_tex", "tex_lit", "torch_render"))
    args = ap.parse_args()

    rin, rout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # library prints must not corrupt the reply stream

    if os.environ.get("NPU_DEVICE", "").isdecimal() and not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = os.environ["NPU_DEVICE"]
    # Sidecar uses NPU/PyTorch rendering only; never load OpenGL/OSMesa on import.
    os.environ["MUJOCO_GL"] = "disable"
    os.environ.pop("PYOPENGL_PLATFORM", None)

    import mujoco
    import numpy as np

    renderer_cls = None if args.mode == "tex_lit" else _load_mj_renderer_cls(args.mode)
    if args.mode == "tex_lit":
        _init_tex_lit_runtime()

    m = d = None
    renderers = {}
    tex_lit_backend = None
    option = mujoco.MjvOption()
    # geom groups the benchmark's own renderer hides: robosuite hides group 0 (collision geoms; the default);
    # dm_control (VLABench) and MetaWorld show groups 0-2, so their ports set LB_SIDE_HIDE_GROUPS to ""
    for g in (x for x in os.environ.get("LB_SIDE_HIDE_GROUPS", "0").split(",") if x.strip()):
        option.geomgroup[int(g)] = 0
    if os.environ.get("LB_SIDE_HIDE_SITES", "").strip().lower() in ("1", "true", "yes"):
        option.sitegroup[:] = 0

    while True:
        msg = _read(rin)
        if msg is None:
            return
        try:
            if msg["op"] == "init":
                with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as t:
                    t.write(msg["xml"])
                    tmp_path = t.name
                try:
                    m = mujoco.MjModel.from_xml_path(tmp_path)
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                d = mujoco.MjData(m)
                renderers.clear()
                tex_lit_backend = _TexLitBackend(m, option) if args.mode == "tex_lit" else None
                info = {
                    "nq": int(m.nq),
                    "nmocap": int(m.nmocap),
                    "mujoco": mujoco.__version__,
                    "mode": args.mode,
                }
                if tex_lit_backend is not None:
                    info["device"] = tex_lit_backend.rt["dev"]
                _write(rout, info)
                continue

            d.qpos[:] = msg["qpos"]
            if m.nmocap:
                d.mocap_pos[:] = msg["mocap_pos"]
                d.mocap_quat[:] = msg["mocap_quat"]
            mujoco.mj_forward(m, d)
            w, h = int(msg["width"]), int(msg["height"])
            if tex_lit_backend is not None:
                rgb, depth = tex_lit_backend.render(d, msg["cam"], w, h)
            else:
                key = (w, h)
                r = renderers.get(key)
                if r is None:
                    r = renderers[key] = renderer_cls(m, height=h, width=w)
                r.update_scene(d, camera=msg["cam"], scene_option=option)
                r.disable_depth_rendering()
                rgb = np.asarray(r.render())
                r.enable_depth_rendering()
                depth = np.asarray(r.render())
                r.disable_depth_rendering()
            # arrays travel as (bytes, dtype, shape): a client under another numpy major cannot unpickle ndarrays
            _write(
                rout,
                {
                    k: (np.ascontiguousarray(v).tobytes(), v.dtype.str, v.shape)
                    for k, v in (("rgb", rgb), ("depth", depth))
                },
            )
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            _write(rout, {"error": f"{type(exc).__name__}: {exc}"[:3000]})


if __name__ == "__main__":
    main()
