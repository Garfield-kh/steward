"""Translate RoboTwin 2.0 blocks_ranking_rgb episode0 to a render-only MJCF.
Robot and camera transforms use the recorded commands and calibrated cameras.
Cube positions are approximations from grasp/release events, not PhysX state.
"""

import argparse
import io
import pathlib
import xml.etree.ElementTree as ET
from xml.etree.ElementTree import SubElement as sub
import numpy as np
from PIL import Image


def vec(x):
    return " ".join(map(str, x))


def frame_size(obs):
    rgb = obs["rgb"]
    if rgb.ndim == 4:
        return rgb.shape[2], rgb.shape[1]
    with Image.open(io.BytesIO(rgb[0])) as image:
        return image.size


def native_window(model, ids, width, height):
    """Preserve focal length on a tile-aligned square, then take the original sensor window."""
    size = max(32, (max(width, height) + 15) // 16 * 16)
    if (size - width) % 2 or (size - height) % 2:
        raise ValueError("An exact centered crop requires even frame dimensions")
    x, y = (size - width) // 2, (size - height) // 2
    fovy = np.deg2rad(model.cam_fovy[ids])
    model.cam_fovy[ids] = np.rad2deg(2 * np.arctan((size / height) * np.tan(fovy / 2)))
    return size, slice(y, y + height), slice(x, x + width)


def robotwin(root, source, episode):
    import collada
    import h5py

    out = root / "robotwin"
    out.mkdir(exist_ok=True, parents=True)
    src = source / "assets/embodiments/aloha-agilex/urdf"
    u = ET.parse(src / "arx5_description_isaac.urdf")
    meshdir = src / "aloha_maniskill_sim/meshes"
    model = ET.Element("mujoco", model="blocks_ranking_rgb")
    sub(model, "compiler", angle="radian", inertiafromgeom="true", eulerseq="XYZ")
    asset = sub(model, "asset")
    w = sub(model, "worldbody")
    sub(
        w, "light", name="ascend_key", pos="0 -0.73 2.04", dir="0 0.5 -1", diffuse=".5 .5 .5", ambient="1 1 1"
    )
    sub(asset, "material", name="worktop", rgba="1 1 1 1", reflectance="0.24", roughness="0.52")

    def box(parent, pos, size, color):
        sub(parent, "geom", type="box", pos=vec(pos), size=vec(size), rgba=vec([*color, 1]), group="1")

    sub(w, "geom", type="box", pos="0 0 .715", size=".6 .35 .025", material="worktop", group="1")
    box(w, [0, 1, 1.5], [3, 0.6, 1.5], [0.97, 0.97, 1])
    box(w, [0, 0, -0.02], [3, 3, 0.02], [0.65, 0.65, 0.65])
    # Share the source visual meshes between the two working arms.
    shapes = {}

    def meshes(key):
        if key in shapes:
            return shapes[key]
        dae = collada.Collada(str(meshdir / key))
        parts = []
        for g in dae.scene.objects("geometry"):
            for tri in g.primitives():
                name = pathlib.Path(key).stem + "_" + str(len(parts))
                color = tri.material.effect.diffuse
                if not isinstance(color, tuple):
                    file = color.sampler.surface.image.path
                    color = np.asarray(Image.open(meshdir / file).convert("RGB")).mean((0, 1)) / 255
                # Keep the source corner normals at hard edges, even for coincident positions.
                verts, rev = np.unique(
                    tri.vertex[tri.vertex_index].reshape(-1, 3), axis=0, return_inverse=True
                )
                faces = rev.reshape(-1, 3)
                with (out / (name + ".obj")).open("w") as handle:
                    np.savetxt(handle, verts, fmt="v %.9g %.9g %.9g")
                    np.savetxt(handle, tri.normal, fmt="vn %.9g %.9g %.9g")
                    ids = np.stack([faces, tri.normal_index], axis=-1).reshape(-1, 6) + 1
                    np.savetxt(handle, ids, fmt="f %d//%d %d//%d %d//%d")
                # A single dark texel represents the black polymer in the source asset.
                # Keep some diffuse return under the renderer's square transfer function.
                if max(color[:3]) < 0.03:
                    color = [0.115, 0.116, 0.13] if max(color[:3]) else [0.045, 0.046, 0.06]
                sub(asset, "mesh", name=name, file=name + ".obj", inertia="shell")
                sub(
                    asset,
                    "material",
                    name=name,
                    rgba=vec([*color[:3], 1]),
                    roughness=".47" if max(color[:3]) < 0.2 else ".42",
                )
                parts.append(name)
        shapes[key] = parts
        return parts

    f = h5py.File(episode, "r")
    controls = f["joint_action/vector"][:]
    if controls.shape != (479, 14):
        f.close()
        raise ValueError("Expected blocks_ranking_rgb, aloha-agilex_clean_50, episode0 (479 steps)")
    cols = []
    base = sub(w, "body", name="footprint", pos="0 -0.65 0", quat=".70710678 0 0 .70710678")
    for side, off in [("fl", 0), ("fr", 7)]:
        bodies = {"footprint": base}
        for k in range(9):
            link = side + ("_base_link" if not k else "_link" + str(k))
            j = next(j for j in u.findall("joint") if j.find("child").get("link") == link)
            pose = j.find("origin")
            b = sub(
                bodies[j.find("parent").get("link")],
                "body",
                name=link,
                pos=pose.get("xyz"),
                euler=pose.get("rpy"),
            )
            bodies[link] = b
            if k:
                sub(b, "joint", type="hinge" if k <= 6 else "slide", axis=j.find("axis").get("xyz"))
                # The recorded command can close past contact. Limit the gap while holding the cube.
                cols.append(
                    controls[:, off + k - 1]
                    if k <= 6
                    else np.maximum(0.018, controls[:, off + 6] * 0.055 - 0.01)
                )
            visual = u.find("link[@name='" + link + "']/visual")
            key = visual.find("geometry/mesh").get("filename").split("/")[-1]
            for name in meshes(key):
                sub(b, "geom", type="mesh", mesh=name, group="1", material=name)
    # Table and wall follow _base_task.py. The clean recording supplies no object poses.
    # Approximate a carried block by the end effector displacement between gripper events.
    for name, side, a, b, color in [
        ("red", "left", 376, 450, [1, 0, 0]),
        ("green", "right", 222, 290, [0, 1, 0]),
        ("blue", "left", 60, 130, [0, 0, 1]),
    ]:
        obj = sub(w, "body", name=name)
        sub(obj, "freejoint")
        box(obj, [0] * 3, [0.018] * 3, color)
        tcp = f["endpose/" + side + "_endpose"][:]
        # Offset the tool origin to the middle of the fingers along local X.
        pose = tcp[np.clip(np.arange(len(tcp)), a, b)]
        qw, qx, qy, qz = pose[:, 3:].T
        axis = np.column_stack(
            (1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy))
        )
        xyz = pose[:, :3] + axis * 0.143
        xyz[:, 2] = np.maximum(0.758, xyz[:, 2])
        xyz[: a + 1, 2] = xyz[b:, 2] = 0.758
        cols.extend(xyz.T)
        # The two horizontal axes are interchangeable on a cube.
        yaw = np.arctan2(1 - 2 * (qx * qx + qz * qz), 2 * (qx * qy - qw * qz))
        cols.extend([np.cos(yaw / 2), np.zeros(len(tcp)), np.zeros(len(tcp)), np.sin(yaw / 2)])
    cams = []
    sizes = set()
    for name, link in zip(
        ["head", "left", "right"], ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
    ):
        obs = f["observation/" + name + "_camera"]
        width, height = frame_size(obs)
        sizes.add((width, height))
        k = obs["intrinsic_cv"][0]
        fy = k[1, 1]
        if not np.allclose([k[0, 0], k[0, 2], k[1, 2]], [fy, width / 2, height / 2]):
            raise ValueError(f"{name} requires an off-center or asymmetric projection")
        sub(w, "camera", name=link, fovy=str(np.degrees(2 * np.arctan(height / (2 * fy)))))
        cams.append(obs["cam2world_gl"][:])
    f.close()
    if len(sizes) != 1:
        raise ValueError(f"Render cameras of different resolutions in separate batches: {sizes}")
    np.save(out / "resolution.npy", sizes.pop())
    np.save(out / "cams.npy", np.stack(cams, 1))
    np.save(out / "state.npy", np.stack(cols, 1))
    ET.ElementTree(model).write(out / "scene.xml")


def preview(path, out, ss):
    from contextlib import closing
    from types import SimpleNamespace
    import mujoco as mj
    from views import Cameras, NAMES

    out.mkdir(exist_ok=True, parents=True)
    m = mj.MjModel.from_xml_path(str(path / "scene.xml"))
    d = mj.MjData(m)
    state = np.load(path / "state.npy")
    cams = np.load(path / "cams.npy")
    ids = [m.camera("robot0_" + n).id for n in NAMES]
    width, height = map(int, np.load(path / "resolution.npy"))
    size, rows, cols = native_window(m, ids, width, height)

    def step(i):
        d.time = i * 0.05
        d.qpos[:] = state[i]
        mj.mj_forward(m, d)
        d.cam_xpos[ids] = cams[i, :, :3, 3]
        d.cam_xmat[ids] = cams[i, :, :3, :3].reshape(3, 9)

    step(0)
    with closing(
        Cameras(SimpleNamespace(model=m, data=d), size=size, backend="t2", ss=ss, temporal=False)
    ) as camera:
        for i in (0, 90, 240, 390, 420, 450):
            step(i)
            rgb, _ = camera.capture(d)[0]
            a = rgb[:, rows, cols].contiguous().cpu().numpy()
            Image.fromarray(np.hstack(a)).save(out / f"rt-{ss}-{i}.png")
            Image.fromarray(a[0]).save(out / f"head-{ss}-{i}.png")
        print("camera reprojection PASS", width, height, ss)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare", nargs=2, type=pathlib.Path, metavar=("ROBOTWIN_ROOT", "EPISODE0_HDF5"))
    cli.add_argument("--build", type=pathlib.Path, default=pathlib.Path("build"))
    cli.add_argument("--ss", type=int, choices=(1, 2), default=2)
    args = cli.parse_args()
    if args.prepare:
        robotwin(args.build, *args.prepare)
    else:
        preview(args.build / "robotwin", pathlib.Path("results/robotwin"), args.ss)
