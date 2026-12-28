"""CPU checks for USD room emitters and randomized table appearances."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdGeom, UsdLux

import npu_view
from npu_surface import StudioShader, _rectangle_light, _room_exposure, _room_gloss, _room_table, rectangle
from physx_stack import Mesh


def test_room_light_uses_composed_world_transform_and_usdlux_inputs(monkeypatch):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Room").AddTranslateOp().Set((0., 0., .8))
    lamp = UsdLux.RectLight.Define(stage, "/Room/Lamp")
    lamp.AddTranslateOp().Set((0., .6, 3.))
    lamp.AddScaleOp().Set((.01,) * 3)
    lamp.GetPrim().CreateAttribute("intensity", Sdf.ValueTypeNames.Float).Set(15000.)
    lamp.CreateIntensityAttr(30000.)
    lamp.CreateWidthAttr(700.)
    lamp.CreateHeightAttr(700.)
    lamp.CreateNormalizeAttr(True)
    lamp.CreateExposureAttr(1.)
    lamp.CreateColorAttr((.1, .5, 1.))
    lamp.CreateSpecularAttr(.5)
    UsdLux.RectLight.Define(stage, "/Dark").CreateIntensityAttr(0.)
    UsdLux.RectLight.Define(stage, "/Hidden").MakeInvisible()
    monkeypatch.setattr(npu_view, "stage_for", lambda _: stage)
    config = dict(default="room", default_pos=[.1, 0., 0.], default_rot=[1., 0., 0., 0.], scale=[.5] * 3)
    light, = npu_view.room_lights(Path("."), config)
    np.testing.assert_allclose(light["center"], [.1, .3, 1.9])
    np.testing.assert_allclose(light["half"], [1.75, 1.75])
    np.testing.assert_allclose(light["diffuse"], np.array([6., 30., 60.]) / 3.5**2)
    np.testing.assert_allclose(light["specular"], light["diffuse"] / 2)
    assert npu_view.room_lights(Path("."), dict(default="Simple_Room_nolight")) == []


def test_rectangle_distance_sidedness_and_reflected_lobe():
    light = rectangle(np.eye(4), 1., 1., [1000.] * 3, False)
    lamp = {k: torch.tensor(v) for k, v in light.items()}
    p = torch.tensor([[0., 0., -1.], [0., 0., -10.], [0., 0., 1.], [0., 0., -1.]])
    up = torch.tensor([[0., 0., 1.]]).expand_as(p)
    rays = up.clone()
    rays[3] *= -1
    diffuse, gloss = _rectangle_light(lamp, p, up, rays, torch.zeros_like(p[:, :1]))
    assert diffuse[0, 0] > diffuse[1, 0] > 0.
    assert diffuse[1, 0] == pytest.approx(1 / (100 * np.pi), rel=.01)
    assert not diffuse[2].any() and not gloss[2:].any()
    _, rough = _rectangle_light(lamp, p, up, rays, torch.ones_like(p[:, :1]))
    assert gloss[0, 0] > rough[0, 0] > 0.
    with pytest.raises(ValueError, match="area"):
        rectangle(np.eye(4), 0., 1., [1.] * 3, True)


def test_neutral_probe_exposure_tracks_authored_light_power():
    lamp = rectangle(np.eye(4), 2., 2., [1000.] * 3, False)
    table = dict(default_pos=[0., 0., -1.5], scale=[1.] * 3)
    gain = _room_exposure([lamp], table)
    assert .5 < gain < _room_exposure([], table) == 1.
    assert _room_exposure([lamp, lamp], table) == pytest.approx(1 / (2 / gain - 1))


def test_mdl_base_layer_tint_and_procedural_conductor(tmp_path):
    pixels = np.full((2, 2, 3), 128, np.uint8)
    path = tmp_path / "finish.mdl"
    path.write_text("layer_1_diffuse_reflection_color: color(1.f, 0.f, 0.f),\n"
                    "diffuse_reflection_color: color(.25f, .5f, 1.f),\nmetalness: 0.f,", encoding="utf8")
    image, rough, metal = _room_table(tmp_path, pixels, .5, 1.)
    np.testing.assert_array_equal(image[0, 0], np.rint(128 * np.array([.25, .5, 1.])**(1 / 2.2)))
    assert rough == .5 and metal == 0.
    path.write_text("color normal_reflectivity = color(.5f, .6f, .7f);\nfloat roughness = .2f;", encoding="utf8")
    image, rough, metal = _room_table(tmp_path, pixels, .5, 0.)
    assert rough == .2 and metal == 1.
    np.testing.assert_array_equal(image[0, 0], np.rint(255 * np.array([.5, .6, .7])**(1 / 2.2)))


def test_colored_emitter_and_contact_change_only_visible_surfaces(monkeypatch):
    monkeypatch.setattr("physx_stack.stage_for", lambda _: None)
    mesh = Mesh(np.eye(3), np.array([[0, 1, 2]]), (.5, .5, .5))
    world = np.eye(4)
    world[2, 3] = 1.
    lamp = rectangle(world, 2., 2., [200., 1000., 3000.], False)
    sky = np.full((128, 256, 3), .2)
    light = SimpleNamespace(rectangles=[lamp], sun=[0., 0., 1.], sky=sky, diffuse=sky, glossy=sky)
    layout = {"Table": dict(default="untextured", default_pos=[0., 0., -.5], scale=[1.] * 3)}
    shader = StudioShader({"table": mesh}, Path("."), layout, light, "cpu", studio=False)
    shader.set_shadows(None, torch.zeros(768, 768), torch.eye(4))
    shader.contact = torch.ones(768**2, 1)
    up = torch.tensor([[[0., 0., 1.]]]).expand(96, 96, 3)
    xyz = torch.zeros_like(up)
    owner = torch.zeros((96, 96), dtype=torch.int32)
    miss = torch.zeros_like(owner, dtype=torch.bool)
    miss[:, 1] = True
    args = (torch.full_like(up, .25), up, -up, xyz, owner, miss, torch.full_like(up[..., :1], .5),
            torch.zeros_like(up[..., :1]), xyz)
    lit = shader._shade_usd(*args)
    shader.contact.zero_()
    dark = shader._shade_usd(*args)
    assert lit[0, 0, 2] > lit[0, 0, 1] > lit[0, 0, 0] > dark[0, 0, 0]
    assert torch.equal(lit[0, 1], dark[0, 1])


def test_gloss_preserves_constant_light_and_both_poles():
    sky = np.ones((16, 32, 3), np.float32)
    sky[:, :, 2] *= .3
    sky[2, 4, 0] *= 40.
    sharp, mid, broad = np.split(_room_gloss(sky), 3, axis=-1)
    for lobe in [sharp, mid, broad]:
        np.testing.assert_allclose(lobe[..., 1], 1., atol=2.e-6)
        np.testing.assert_allclose(lobe[..., 2], .3, atol=2.e-6)
        assert np.ptp(lobe[[0, -1]], axis=1).max() < 1.e-6
    assert sharp[..., 0].max() > mid[..., 0].max() > broad[..., 0].max()


def test_gloss_rotates_with_panorama_across_wrap():
    sky = np.zeros((16, 32, 3), np.float32)
    sky[6, 30, 1] = 10.
    rotated = _room_gloss(np.roll(sky, 4, axis=1))
    np.testing.assert_allclose(rotated, np.roll(_room_gloss(sky), 4, axis=1), atol=1.e-6)


def test_parallel_rectangle_irradiance_falls_away_from_axis():
    lamp = rectangle(np.eye(4), 3., 3., [1000.] * 3, False)
    light = {k: torch.tensor(v) for k, v in lamp.items()}
    p = torch.tensor([[x / 10, 0., -1.] for x in range(8)])
    up = torch.tensor([[0., 0., 1.]]).expand_as(p)
    irradiance, _ = _rectangle_light(light, p, up, up, torch.ones_like(up[:, :1]))
    ratio = 1.5 / np.hypot(1.5, 1.)
    expected = 4 * ratio * np.arctan(ratio) / np.pi
    assert irradiance[0, 0] == pytest.approx(expected, abs=.02)
    assert (irradiance[1:] < irradiance[:-1]).all()
