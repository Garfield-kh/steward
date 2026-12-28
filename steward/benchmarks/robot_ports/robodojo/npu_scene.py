"""Render the general RoboDojo layouts on T2 from live MuJoCo body poses."""
import json
from pathlib import Path

import numpy as np
import torch

from dojo_tasks import object_records
from npu_surface import _attributes
from npu_view import NpuView
from physx_stack import Mesh, matrix, robot, stage_for
from physx_surface import add_housings
from steward.ego.lite_port_motion import rigid


def _transform(data, key):
    body = data.body(key)
    return rigid(body.xpos, body.xmat.reshape(3, 3))


def _studio(layout):
    """Only the X5 mahogany set has the calibrated table and room material maps."""
    return ((layout.get("Table") or {}).get("default") == "material_0122"
            and layout["Room"]["default"] == "Simple_Room_nolight")


def _drops(model, layout):
    """Represent each simulated liquid particle once at its actual collision radius."""
    from dojo_geometry import RGB

    # Subdivide the eight faces of a unit octahedron onto the sphere.
    axes = np.vstack((np.eye(3), -np.eye(3)))
    triangles = axes[[[0, 1, 2], [1, 3, 2], [3, 4, 2], [4, 0, 2],
                      [1, 0, 5], [3, 1, 5], [4, 3, 5], [0, 4, 5]]]
    for _ in range(2):
        mid = triangles + np.roll(triangles, -1, axis=1)
        mid /= np.linalg.norm(mid, axis=-1, keepdims=True)
        triangles = np.concatenate((triangles, mid), axis=1)
        triangles = triangles[:, [[0, 3, 5], [1, 4, 3], [2, 5, 4], [3, 4, 5]]].reshape(-1, 3, 3)
    vertices, indices = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3).astype(np.int32)
    for entries in layout["Fluid"].values():
        for fluid in entries:
            suffix = fluid["label"].removeprefix("wine")
            # Use the named hue of the MDL for the opaque particle approximation.
            mdl = fluid["visual"]["visual_mdl_path"]
            hue = Path(mdl).stem.split("_")[-1].lower()
            for i in range(9):
                name = f"drop{suffix}_{i}"
                geom = model.geom(int(model.body(name).geomadr[0]))
                color = tuple(map(float, RGB[hue].split())) if hue in RGB else tuple(geom.rgba[:3])
                yield name, Mesh(vertices * geom.size[0], faces, color)


def _fit_panels(mesh, centers, half, iterations):
    """Fit the open USD shell to the collision panels once, relaxing edge strain in 3D."""
    points, weld = np.unique(mesh.vertices.astype(float), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    faces = weld[mesh.faces]
    edges = np.stack((faces, np.roll(faces, 1, axis=1)), axis=-1).reshape(-1, 2)
    a, b = np.unique(np.sort(edges, axis=1), axis=0).T
    count = len(points)
    degree = np.bincount(a, minlength=count) + np.bincount(b, minlength=count)
    lengths = np.linalg.norm(points[a] - points[b], axis=1)
    center = np.bincount(weld, centers) / np.bincount(weld)
    # A soft thickness constraint leaves local folds free. Jacobi edge
    # corrections also let the sleeves widen as their hollow cross section settles.
    for _ in range(iterations):
        z = points[:, 2] - center
        points[:, 2] -= .3 * (z - np.clip(z, -half, half))
        delta = points[a] - points[b]
        strain = lengths / np.maximum(np.linalg.norm(delta, axis=1), 1.e-9) - 1.
        correction = (delta * strain[:, None]).T
        move = [np.bincount(a, x, count) - np.bincount(b, x, count) for x in correction]
        points += np.stack(move, axis=1) / np.maximum(1, degree[:, None])
    return points[weld]


class _Panels:
    """Bind the original shirt surface to the three passive garment hinges."""

    def __init__(self, model, name, mesh, particles, table):
        self.name, self.mesh = name, mesh
        self.table_half = np.asarray(table["scale"]) * .5
        self.links = {}
        pivots = []
        for joint in ("left", "right", "hem"):
            link = int(model.joint(joint).bodyid[0])
            pivot = model.body(link).pos
            pivots.append(pivot)
            self.links[f"{name}@{joint}"] = link, rigid(-pivot)
        # Blend over one typical edge on either side of each hinge. Shared
        # vertices stay connected and coincident UV seam copies move together.
        a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
        lengths = np.linalg.norm(np.concatenate((a - b, b - c, c - a)), axis=1)
        width = max(float(np.median(lengths)), 1.e-6)
        x, y = mesh.vertices[:, :2].T
        distances = np.stack((pivots[0][0] - x, x - pivots[1][0], pivots[2][1] - y))
        weights = np.clip(.5 + distances / (2 * width), 0., 1.)
        weights[2] *= 1. - weights[0] - weights[1]
        self.weights = weights[..., None]
        centers = weights.T @ np.asarray(pivots)[:, 2]
        self.rest = _fit_panels(mesh, centers, particles["solid_rest_offset"],
                                particles["solver_position_iteration_count"])
        self.previous = None

    def deform(self, frames):
        local = np.linalg.inv(frames[self.name]) @ np.stack([frames[k] for k in (*self.links, "table")])
        if np.array_equal(self.previous, local):
            return False
        links, table = local[:-1], local[-1]
        moved = self.rest @ links[:, :3, :3].transpose(0, 2, 1) + links[:, None, :3, 3]
        xyz = self.rest + (self.weights * (moved - self.rest)).sum(axis=0)
        # The collision panels have rectangular hems. Real cuffs can extend
        # beyond them. Project only those points inside the solid tabletop.
        points = (xyz - table[:3, 3]) @ table[:3, :3]
        inside = (np.abs(points) < self.table_half).all(axis=1)
        lift = self.table_half[2] - points[inside, 2]
        xyz[inside] += lift[:, None] * table[:3, 2]
        self.mesh.vertices[:] = xyz
        self.previous = local
        return True


class NpuScene(NpuView):
    """Keep a single USD geometry pack and bind it to the task's live bodies."""

    def __init__(self, model, data, profile, assets, task, layout, device):
        device = torch.device(device)
        if device.type != "npu" or device.index != 0:
            raise ValueError("T2 requires logical npu:0. Pin the physical card with ASCEND_RT_VISIBLE_DEVICES")
        from usd_scene import load_parts, moving_part

        saved = layout if isinstance(layout, dict) else json.loads(Path(layout).read_bytes())
        self.cameras = {c["id"] for c in profile["cameras"]}
        self.fixed, self.moving = {}, {}
        self.bodies = {link["body"] for link in profile["links"]}
        self.panels = None
        meshes, cache = {}, {}
        if saved.get("Table"):
            table = saved["Table"]
            self.fixed["table"] = matrix(table["default_pos"] + table["default_ori"])
        for name, obj, folder in object_records(assets, saved, include_stand=True):
            category = folder.parent.name
            if category in {"camera_stand", "conveyor", "photo"}:
                self.fixed[name] = matrix(obj["default_pos"] + obj["default_ori"])
            else:
                self.bodies.add(name)
            if category == "Top_Long" and obj.get("type") != "cluttered":
                from npu_garment import load_garment
                # Keep this one deforming mesh first for T2's partial culling refresh.
                mesh = load_garment(assets, saved)
                root = matrix(obj["default_pos"] + obj["default_ori"])
                mesh.vertices[:] = (mesh.vertices - root[:3, 3]) @ root[:3, :3]
                self.panels = _Panels(model, name, mesh, obj["physics"]["particle_system"], saved["Table"])
                self.moving.update(self.panels.links)
                meshes = {name + "#0": mesh, **meshes}
                continue
            file = folder / ("object.usd" if category in {"camera_stand", "photo"} else "object.usdz")
            key = file, tuple(obj["scale"])
            if key not in cache:
                cache[key] = load_parts(*key)
            for i, (path, mesh) in enumerate(cache[key].items()):
                joint = moving_part(category, path, name)
                body = name
                if joint:
                    body = name + "@part"
                    if body not in self.moving:
                        # USD parts are in object space. Preserve the pivot offset to the child link.
                        link = int(model.joint(joint).bodyid[0])
                        offset = np.linalg.inv(_transform(data, link)) @ _transform(data, name)
                        self.moving[body] = link, offset
                meshes[f"{body}#{i}"] = mesh
        if saved.get("Fluid"):
            for name, mesh in _drops(model, saved):
                self.bodies.add(name)
                meshes[name] = mesh
        stage = stage_for(assets / "Robots/x5/ARX.usd")
        _, arm = robot(stage)
        add_housings(stage.GetDefaultPrim(), arm)
        for side in "LR":
            meshes.update({side + "_" + name: mesh for name, mesh in arm.items()})
        super().__init__(meshes, assets, saved, device, studio=_studio(saved))

    def frames(self, data):
        """Return world-from-local transforms for object roots, X5 links and articulated parts."""
        frames = {key: pose.copy() for key, pose in self.fixed.items()}
        frames.update({key: _transform(data, key) for key in self.bodies})
        frames.update({key: _transform(data, link) @ offset for key, (link, offset) in self.moving.items()})
        return frames

    def capture(self, data, name, spec, camera):
        """Render an X5 world-from-optical pose at the supplied calibration."""
        if name not in self.cameras:
            raise ValueError(f"Unknown X5 camera {name}")
        if self.renderer is None:
            raise RuntimeError("NPU view has been closed")
        frames = self.frames(data)
        if self.panels is not None and self.panels.deform(frames):
            from npu_garment import _replace_vertices
            from proxy2real_render.ascrip_kernels.layout import CHUNK_SIZE
            mesh = self.panels.mesh
            _replace_vertices(self.renderer.scene, mesh, CHUNK_SIZE)
            self.shader.attrs[:len(mesh.faces)].copy_(torch.as_tensor(_attributes(mesh), device=self.device))
            self.previous = None
        return self.render(frames, camera, spec)
