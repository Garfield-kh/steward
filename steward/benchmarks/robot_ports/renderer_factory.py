"""Shared renderer selection and loading for benchmark robot ports.

Controlled by ``STEWARD_BENCH_RENDERER`` (default ``"native"``):
  - ``native``: the benchmark environment's built-in renderer (official-comparable).
  - ``npu_tex`` (alias ``t2``): textured clay NPU renderer (``steward_npu.renderer_tex.TexNpuRenderer``),
    in-process when MuJoCo >= 3 and importable (unless ``STEWARD_RENDER_SIDECAR=1`` or ``LB_SIDE_PY`` is set),
    otherwise isolated via ``render_sidecar.py --mode npu_tex``.
  - ``tex_lit`` (aliases ``t3``, ``torch_lit``): PyTorch lit rasterizer (lighting, textures, shadows,
    reflections, transparency, and metric depth) via ``render_sidecar.py --mode tex_lit``.
  - ``torch_render``: backward-compatible sidecar alias (``render_sidecar.py --mode torch_render``).
  - ``module.path:factory_fn``: external pluggable renderer factory returning either an object with
    ``.render(cam, width, height) -> (rgb_u8, depth_f64)`` or a ``mujoco.Renderer``-compatible object/class.
"""
from __future__ import annotations

import atexit
import importlib
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

SUPPORTED_RENDERERS = "native, npu_tex (t2), tex_lit (t3, torch_lit), torch_render, or module.path:factory_fn"

_ALIASES = {
    "native": ("native", "native"),
    "npu_tex": ("npu_tex", "npu_tex"),
    "t2": ("npu_tex", "npu_tex"),
    "tex_lit": ("tex_lit", "tex_lit"),
    "t3": ("tex_lit", "tex_lit"),
    "torch_lit": ("tex_lit", "tex_lit"),
    "torch_render": ("torch_render", "torch_render"),
}


def parse_renderer(value: str | None = None) -> tuple[str, str]:
    """Parse ``STEWARD_BENCH_RENDERER`` into ``(kind, canonical_spec)``."""
    raw = os.environ.get("STEWARD_BENCH_RENDERER", "native") if value is None else value
    spec = (raw or "").strip()
    if not spec:
        return ("native", "native")
    low = spec.lower()
    if low in _ALIASES:
        return _ALIASES[low]
    if ":" in spec:
        mod_path, attr = spec.split(":", 1)
        if mod_path.strip() and attr.strip():
            return ("plugin", spec)
        raise ValueError(f"invalid plugin renderer spec {spec!r}; expected 'module.path:factory_fn'")
    raise ValueError(f"unsupported STEWARD_BENCH_RENDERER {spec!r}; expected one of: {SUPPORTED_RENDERERS}")


def renderer_choice(value: str | None = None) -> str:
    """Return the normalized renderer name or plugin spec."""
    return parse_renderer(value)[1]


def is_native(value: str | None = None) -> bool:
    """Return True when the active renderer is ``native``."""
    return parse_renderer(value)[0] == "native"


def _make_mj_option(hide_groups=(0,), hide_sites: bool = False):
    import mujoco

    option = mujoco.MjvOption()
    for g in hide_groups:
        option.geomgroup[int(g)] = 0
    if hide_sites:
        option.sitegroup[:] = 0
    return option


class InProcessMjCameras:
    """In-process wrapper around a ``mujoco.Renderer``-compatible class (such as ``TexNpuRenderer``)."""

    def __init__(self, port, renderer_cls, *, hide_groups=(0,), hide_sites: bool = False):
        self.port = port
        self.renderer_cls = renderer_cls
        self.renderers: dict[tuple[int, int], Any] = {}
        self.option = _make_mj_option(hide_groups=hide_groups, hide_sites=hide_sites)

    def render(self, cam, width: int, height: int):
        key = (int(width), int(height))
        r = self.renderers.get(key)
        if r is None:
            r = self.renderers[key] = self.renderer_cls(self.port.m, height=key[1], width=key[0])
        r.update_scene(self.port.d, camera=cam, scene_option=self.option)
        r.disable_depth_rendering()
        rgb = r.render()
        r.enable_depth_rendering()
        metres = r.render()
        r.disable_depth_rendering()
        return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)

    def close(self) -> None:
        for r in self.renderers.values():
            if hasattr(r, "close"):
                try:
                    r.close()
                except Exception:  # noqa: BLE001
                    pass
        self.renderers.clear()


class _MjRendererInstanceAdapter:
    """Adapter for a plugin factory that returns a single ``mujoco.Renderer``-compatible instance."""

    def __init__(self, port, renderer_obj, *, hide_groups=(0,), hide_sites: bool = False):
        self.port = port
        self.renderer = renderer_obj
        self.option = _make_mj_option(hide_groups=hide_groups, hide_sites=hide_sites)

    def render(self, cam, width: int, height: int):
        r = self.renderer
        r.update_scene(self.port.d, camera=cam, scene_option=self.option)
        if hasattr(r, "disable_depth_rendering"):
            r.disable_depth_rendering()
        rgb = r.render()
        if hasattr(r, "enable_depth_rendering"):
            r.enable_depth_rendering()
            metres = r.render()
            r.disable_depth_rendering()
        else:
            metres = np.zeros((int(height), int(width)), dtype=np.float64)
        return np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(metres, dtype=np.float64)

    def close(self) -> None:
        if hasattr(self.renderer, "close"):
            try:
                self.renderer.close()
            except Exception:  # noqa: BLE001
                pass


def _extract_xml(port) -> str:
    sim = getattr(port, "sim", None)
    if sim is not None and hasattr(sim, "model") and hasattr(sim.model, "get_xml"):
        return sim.model.get_xml()
    env = getattr(port, "env", None)
    env_sim = getattr(env, "sim", None) if env is not None else None
    if env_sim is not None and hasattr(env_sim, "model") and hasattr(env_sim.model, "get_xml"):
        return env_sim.model.get_xml()
    import mujoco

    with tempfile.NamedTemporaryFile("r", suffix=".xml") as f:
        mujoco.mj_saveLastXML(f.name, port.m)
        with open(f.name) as rf:
            return rf.read()


class SidecarCameras:
    """Run ``render_sidecar.py`` in a dedicated Python subprocess (``$LB_SIDE_PY`` or ``sys.executable``).

    Sends the episode's compiled MJCF XML once and kinematic state (``qpos``, ``mocap_pos``, ``mocap_quat``) per frame.
    """

    def __init__(self, port, *, mode: str = "torch_render", hide_groups=(0,), hide_sites: bool = False):
        side = os.path.join(os.path.dirname(os.path.abspath(__file__)), "render_sidecar.py")
        env = dict(os.environ)
        if os.environ.get("LB_SIDE_PYTHONPATH"):
            env["PYTHONPATH"] = os.environ["LB_SIDE_PYTHONPATH"]
        if os.environ.get("LB_SIDE_LD_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = os.environ["LB_SIDE_LD_LIBRARY_PATH"]
        if os.environ.get("NPU_DEVICE") and not env.get("ASCEND_RT_VISIBLE_DEVICES"):
            env["ASCEND_RT_VISIBLE_DEVICES"] = os.environ["NPU_DEVICE"]
        env["MUJOCO_GL"] = "disable"
        env.pop("PYOPENGL_PLATFORM", None)
        env.setdefault("LB_SIDE_HIDE_GROUPS", ",".join(str(int(g)) for g in hide_groups))
        env.setdefault("LB_SIDE_HIDE_SITES", "1" if hide_sites else "0")

        py = os.environ.get("LB_SIDE_PY") or sys.executable
        self.mode = mode
        self.port = port
        self.proc = subprocess.Popen(
            [py, "-u", side, "--mode", mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        atexit.register(self.close)
        info = self._call({"op": "init", "xml": _extract_xml(port)})
        if info["nq"] != port.m.nq or info["nmocap"] != port.m.nmocap:
            self.close()
            raise SystemExit(
                f"render sidecar model differs: {info} vs nq={port.m.nq} nmocap={port.m.nmocap}"
            )
        print("render sidecar:", json.dumps(info), flush=True)

    def _call(self, msg: dict) -> dict:
        if self.proc.poll() is not None:
            raise RuntimeError(f"render sidecar exited (rc={self.proc.poll()})")
        raw = pickle.dumps(msg, protocol=4)
        self.proc.stdin.write(struct.pack("<Q", len(raw)) + raw)
        self.proc.stdin.flush()
        head = self.proc.stdout.read(8)
        if len(head) < 8:
            raise RuntimeError(f"render sidecar exited (rc={self.proc.poll()})")
        reply = pickle.loads(self.proc.stdout.read(struct.unpack("<Q", head)[0]))
        if isinstance(reply, dict) and reply.get("error"):
            raise RuntimeError(f"render sidecar ({self.mode}) error: {reply['error']}")
        return reply

    def render(self, cam, width: int, height: int):
        d = self.port.d
        rep = self._call({
            "op": "render",
            "qpos": np.asarray(d.qpos, dtype=np.float64).tolist(),
            "mocap_pos": np.asarray(d.mocap_pos, dtype=np.float64).tolist() if self.port.m.nmocap else [],
            "mocap_quat": np.asarray(d.mocap_quat, dtype=np.float64).tolist() if self.port.m.nmocap else [],
            "cam": cam,
            "width": int(width),
            "height": int(height),
        })

        def _arr(v):
            return np.frombuffer(v[0], dtype=np.dtype(v[1])).reshape(v[2]).copy() if isinstance(v, tuple) else v

        return (
            np.ascontiguousarray(_arr(rep["rgb"]), dtype=np.uint8),
            np.asarray(_arr(rep["depth"]), dtype=np.float64),
        )

    def close(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is None:
            return
        self.proc = None
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except OSError:
            pass


def load_plugin(spec: str, port, *, hide_groups=(0,), hide_sites: bool = False):
    """Import ``module.path:factory_fn`` and return ``factory_fn(port)``."""
    mod_path, attr_path = spec.split(":", 1)
    obj = importlib.import_module(mod_path.strip())
    for part in attr_path.strip().split("."):
        obj = getattr(obj, part)
    renderer = obj(port)
    if isinstance(renderer, type):
        return InProcessMjCameras(port, renderer, hide_groups=hide_groups, hide_sites=hide_sites)
    if hasattr(renderer, "update_scene") and callable(getattr(renderer, "render", None)):
        return _MjRendererInstanceAdapter(port, renderer, hide_groups=hide_groups, hide_sites=hide_sites)
    if not callable(getattr(renderer, "render", None)):
        raise TypeError(
            f"plugin renderer {spec!r} returned {type(renderer).__name__!r} without a callable .render method"
        )
    return renderer


def _mujoco_major() -> int:
    try:
        import mujoco

        return int(str(mujoco.__version__).split(".", 1)[0])
    except Exception:  # noqa: BLE001
        return 0


def _try_import_npu_tex():
    try:
        from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer

        return TexNpuRenderer
    except Exception:  # noqa: BLE001
        return None


def load_mujoco_renderer(port, *, hide_groups=(0,), hide_sites: bool = False):
    """Shared renderer entrypoint for MuJoCo benchmark ports.

    Returns ``None`` for ``native``; otherwise returns an object providing
    ``.render(cam, width, height) -> (rgb_u8, depth_f64)``.
    """
    kind, spec = parse_renderer()
    if kind == "native":
        return None
    if kind == "plugin":
        return load_plugin(spec, port, hide_groups=hide_groups, hide_sites=hide_sites)
    if kind == "npu_tex":
        force_sidecar = os.environ.get("STEWARD_RENDER_SIDECAR", "").strip() == "1"
        side_py_set = bool(os.environ.get("LB_SIDE_PY", "").strip()) and os.environ.get(
            "STEWARD_RENDER_SIDECAR", ""
        ).strip() != "0"
        if not force_sidecar and not side_py_set and _mujoco_major() >= 3:
            tex_cls = _try_import_npu_tex()
            if tex_cls is not None:
                return InProcessMjCameras(port, tex_cls, hide_groups=hide_groups, hide_sites=hide_sites)
        return SidecarCameras(port, mode="npu_tex", hide_groups=hide_groups, hide_sites=hide_sites)
    if kind == "tex_lit":
        return SidecarCameras(port, mode="tex_lit", hide_groups=hide_groups, hide_sites=hide_sites)
    if kind == "torch_render":
        return SidecarCameras(port, mode="torch_render", hide_groups=hide_groups, hide_sites=hide_sites)
    raise ValueError(f"unsupported renderer kind {kind!r}")
