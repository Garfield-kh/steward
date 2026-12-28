"""Host checks for T2 scene bindings and the device shader's numerical contract."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("pxr")
import npu_scene
from npu_scene import NpuScene, _Panels, _drops, _fit_panels, _studio
from npu_surface import StudioShader, _atlas_edge
from npu_view import NpuView
from physx_light import Lighting
from physx_stack import Mesh


def test_scene_rejects_a_host_device_before_loading_assets():
    with pytest.raises(ValueError, match="logical npu:0"):
        NpuScene(None, None, None, None, None, None, "cpu")


def test_studio_maps_require_both_the_room_and_the_table():
    room = {"default": "Simple_Room_nolight"}
    mahogany = {"default": "material_0122"}
    assert _studio({"Table": mahogany, "Room": room})
    assert not _studio({"Table": mahogany, "Room": {"default": "base0"}})
    assert not _studio({"Table": {"default": "oak"}, "Room": room})
    assert not _studio({"Room": room})


def test_object_roots_fixed_frames_and_screen_pivot_follow_live_poses(monkeypatch, tmp_path):
    mj = pytest.importorskip("mujoco")
    import usd_scene

    model = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="laptop" pos=".1 .2 .3">
            <freejoint/><geom type="sphere" size=".02"/>
            <body pos="0 .06 .01"><joint name="screen" axis="1 0 0"/><geom type="sphere" size=".01"/></body>
          </body>
        </worldbody></mujoco>""")
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    def item(name):
        return dict(label=name, category_idx=1, scale=[1, 1, 1], default_pos=[.2, .3, .4], default_ori=[1, 0, 0, 0])

    layout = dict(Articulation={"laptop": [item("laptop")]}, Table=item("table"),
                  Geometry={k: [item(k)] for k in ("camera_stand", "photo", "conveyor")})
    layout["Table"]["default"] = "material_0122"
    layout["Room"] = dict(default="Simple_Room_nolight")
    profile = dict(links=[], cameras=[dict(id="cam_head")])
    parts = Mock(return_value={"/body": object(), "/E_displayer_screen": object()})
    monkeypatch.setattr(usd_scene, "load_parts", parts)
    monkeypatch.setattr(npu_scene, "torch", SimpleNamespace(device=lambda _: SimpleNamespace(type="npu", index=0)))
    monkeypatch.setattr(npu_scene, "stage_for", lambda _: Mock())
    monkeypatch.setattr(npu_scene, "robot", lambda _: ([], {}))
    monkeypatch.setattr(npu_scene, "add_housings", lambda *_: None)
    init = Mock(return_value=None)
    monkeypatch.setattr(NpuView, "__init__", init)
    view = NpuScene(model, data, profile, tmp_path, "store_laptop_and_headphones", layout, "npu:0")
    assert "laptop@part#1" in init.call_args.args[0] and init.call_args.kwargs["studio"]
    assert {a.args[0].parent.parent.name: a.args[0].suffix for a in parts.call_args_list} == {
        "camera_stand": ".usd", "conveyor": ".usdz", "photo": ".usd", "laptop": ".usdz"}
    initial = view.frames(data)
    np.testing.assert_allclose(initial["laptop@part"], initial["laptop"])
    data.qpos[0] += .1
    data.qpos[-1] = np.pi / 2
    mj.mj_forward(model, data)
    moved = view.frames(data)
    for name in ("camera_stand", "conveyor", "photo", "table"):
        np.testing.assert_allclose(moved[name][:3, 3], [.2, .3, .4])
    np.testing.assert_allclose(moved["laptop"][:3, 3], [.2, .2, .3])
    np.testing.assert_allclose(moved["laptop@part"] @ [0., .06, .11, 1.], [.2, .16, .31, 1.])
    with pytest.raises(ValueError, match="camera"):
        view.capture(data, "typo", {}, np.eye(4))
    view.renderer, view.render = Mock(), Mock()
    spec, optical = {}, np.eye(4)
    assert view.capture(data, "cam_head", spec, optical) is view.render.return_value
    args = view.render.call_args.args
    np.testing.assert_array_equal(args[0]["laptop@part"], moved["laptop@part"])
    assert args[1] is optical and args[2] is spec
    view.close()
    with pytest.raises(RuntimeError, match="closed"):
        view.capture(data, "cam_head", spec, optical)


def test_fluid_particle_mesh_uses_the_collider_radius_and_named_hue():
    mj = pytest.importorskip("mujoco")
    spheres = "".join(f'<body name="drop_2_{i}"><geom type="sphere" size=".006"/></body>' for i in range(9))
    model = mj.MjModel.from_xml_string(f"<mujoco><worldbody>{spheres}</worldbody></mujoco>")
    fluid = dict(label="wine_2", visual=dict(visual_mdl_path="$Robodojo_ASSETS/Material/Fluid/Linen_Red.mdl"))
    drops = dict(_drops(model, {"Fluid": {"wuliangye": [fluid]}}))
    assert set(drops) == {f"drop_2_{i}" for i in range(9)}
    mesh = drops["drop_2_1"]
    assert mesh.color[0] > max(mesh.color[1:])
    np.testing.assert_allclose(np.linalg.norm(mesh.vertices, axis=1), .006)
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    assert ((np.cross(b - a, c - a) * a).sum(axis=1) > 0).all()


def test_panel_hinges_move_a_single_surface_without_tearing_uv_seams():
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="target" pos=".1 .2 .3" quat="1 0 0 1">
            <freejoint/><geom type="sphere" size=".02"/>
            <body pos="-.08 .07 0"><joint name="left" axis="0 1 0"/><geom type="sphere" size=".01"/></body>
            <body pos=".08 .07 0"><joint name="right" axis="0 -1 0"/><geom type="sphere" size=".01"/></body>
            <body><joint name="hem" axis="-1 0 0"/><geom type="sphere" size=".01"/></body>
          </body>
        </worldbody></mujoco>""")
    data = mj.MjData(model)
    points = np.array([[-.18, .07, 0.], [.18, .07, 0.], [0., -.1, 0.], [0., .05, 0.], [-.18, .07, 0.]])
    triangles = points[:, None, :] + np.array([[0., 0., 0.], [.003, 0., 0.], [0., .003, 0.]])
    mesh = Mesh(triangles.reshape(-1, 3), np.arange(15).reshape(-1, 3), (1., 1., 1.))
    particles = dict(solid_rest_offset=.0025, solver_position_iteration_count=32)
    panels = _Panels(model, "target", mesh, particles, {"scale": [1., 1., .05]})
    view = NpuScene.__new__(NpuScene)
    view.bodies, view.fixed, view.moving = {"target"}, {"table": np.eye(4)}, panels.links
    for i in range(3):
        data.qpos[0] += .1
        data.qpos[7:] = 0.
        data.qpos[7 + i] = np.pi / 2
        mj.mj_forward(model, data)
        assert panels.deform(view.frames(data))
        assert not panels.deform(view.frames(data))
        expected = points.copy()
        expected[i] = [[-.08, .07, .1], [.08, .07, .1], [0., 0., .1]][i]
        expected[-1] = expected[0]
        np.testing.assert_allclose(mesh.vertices[::3], expected, atol=1.e-7)
    # Rigid translation alone changes contact, even with no hinge motion.
    frames = view.frames(data)
    frames["table"] = frames["target"].copy()
    frames["table"][:3, 3] += [0., 0., -.023]
    assert panels.deform(frames)
    assert mesh.vertices[:, 2].min() == pytest.approx(.002)
    assert mesh.vertices[6, 2] == pytest.approx(.1)
    frames["target"][0, 3] += 1.
    for key in panels.links:
        frames[key][0, 3] += 1.
    assert panels.deform(frames)
    np.testing.assert_allclose(mesh.vertices[::3], expected, atol=1.e-7)


def test_fitting_the_open_shirt_preserves_edge_lengths_better_than_scaling_height():
    x, y = np.meshgrid(np.linspace(-.05, .05, 21), np.linspace(-.02, .02, 9))
    z = .04 * np.sin(60 * x)
    vertices = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    cells = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = (cells[:, None] + [0, 1, 22, 0, 22, 21]).reshape(-1, 3)
    mesh = Mesh(vertices, faces, (1., 1., 1.))
    fitted = _fit_panels(mesh, np.zeros(len(vertices)), .0025, 32)
    scaled = vertices.copy()
    scaled[:, 2] *= .0025 / np.max(z)

    def lengths(points):
        return np.linalg.norm(points[faces] - points[np.roll(faces, 1, axis=1)], axis=-1)

    reference = lengths(vertices)
    assert np.abs(lengths(fitted) - reference).mean() < np.abs(lengths(scaled) - reference).mean()
    assert .002 < np.ptp(fitted[:, 2]) < .02


def test_texture_budget_counts_unique_images_and_reserves_the_table():
    meshes = {str(i): SimpleNamespace(texture=object()) for i in range(80)}
    side = _atlas_edge(meshes)
    assert side ** 2 * len(meshes) + 768**2 < 2**24
    assert _atlas_edge(dict.fromkeys(meshes, meshes["0"])) == 512


def test_conveyor_shading_matches_the_base_color_dome_without_a_table(monkeypatch):
    import physx_stack

    monkeypatch.setattr(physx_stack, "stage_for", lambda _: None)
    tri = np.array([[0, 1, 2]], np.int32)
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    rgb = np.array([72, 128, 183], np.uint8)
    mesh = Mesh(points, tri, tuple(rgb / 255))
    meshes = {"target#0": mesh, "room_0": mesh}
    light = Lighting.__new__(Lighting)
    light.sky = np.full((128, 256, 3), .3, np.float32)
    light.diffuse, light.glossy = light.sky * 2, light.sky * .5
    light.sun = np.array([0., 0., 1.])
    shader = StudioShader(meshes, Path("."), {}, light, "cpu", studio=False)
    assert shader.table_id == 0 and shader.block_ids is None and shader.fabric is None
    shader.set_shadows(None, torch.zeros(768, 768), torch.eye(4))
    h = w = 96
    camera = torch.diag(torch.tensor([1., -1., -1., 1.]))
    camera[2, 3] = 1.
    batch = SimpleNamespace(world_from_camera=camera, poses=torch.eye(4).reshape(1, 16).repeat(2, 1),
                            rays=torch.zeros(1, w + 1 + h))
    depth = torch.ones(h, w)
    triangles = torch.zeros(h, w, dtype=torch.int32)
    triangles[0] = 2147483647
    image = shader.shade(depth, triangles, batch, None)
    normals = np.zeros((h, w, 3), np.float32)
    normals[..., 2] = 1.
    ids = np.zeros((h, w), np.int32)
    ids[0] = -1
    expected = light.shade(rgb, normals, -normals, np.zeros_like(ids), ids, .022)
    np.testing.assert_array_equal(image.numpy(), expected)
    shader.overhead_irradiance = .4
    bright = shader.shade(depth, triangles, batch, None)
    assert (bright[1:] > image[1:]).all()
    assert torch.equal(bright[0], image[0])
