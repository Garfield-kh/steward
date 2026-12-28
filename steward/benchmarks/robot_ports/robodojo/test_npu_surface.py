"""CPU checks for X5 reflections, environment lighting and room visibility."""

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("pxr")
from npu_surface import (
    _overhead_axis, _overhead_light, _pad_return, _room_bounds, _rounded_box, _table_wall_visibility, StudioShader,
)


def test_box_support_recovers_mesh_center_half_lengths_and_fillet():
    center = np.array([.010, .020, -.005])
    half = np.array([.013, .018, .023])
    radius = .003
    corners = np.array(list(itertools.product((-1., 1.), repeat=3)))
    diagonal = corners * (half - radius + radius / np.sqrt(3))
    axial = np.concatenate([np.diag(half), -np.diag(half)])
    shape = _rounded_box(np.concatenate([diagonal, axial]) + center)
    np.testing.assert_allclose(shape[0], center, atol=1.e-7)
    np.testing.assert_allclose(shape[1], half, atol=1.e-7)
    assert shape[2] == pytest.approx(radius)


def sample(boxes, colors, points, directions, normals, rough=.2, sun=(0., 0., 1.)):
    count = len(boxes)
    half = torch.tensor([[.02, .01, .015]]).expand(count, 3)
    return _pad_return(boxes, torch.zeros(count, 3), half, torch.full((count,), .002),
                       torch.tensor(colors), torch.tensor(sun), torch.tensor(points),
                       torch.tensor(directions), torch.tensor(normals), torch.tensor([[rough]]))


def test_projected_corners_rotate_with_the_object_and_reject_backward_hits():
    box = torch.eye(4)[None]
    # This off-axis reflection misses the old sphere with a 20 mm radius.
    points = [[.0195, .008, .04]] * 2
    rays = [[0., 0., -1.], [0., 0., 1.]]
    normals = [[1., 0., 0.]] * 2
    first = sample(box, [[1., .1, .2]], points, rays, normals)
    assert first[0, 0] > .5 and not first[1].any()
    box[0, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
    assert not sample(box, [[1., .1, .2]], points, rays, normals).any()


def test_nearest_box_supplies_its_own_dye_and_opposing_finger_dims_it():
    boxes = torch.eye(4)[None].repeat(2, 1, 1)
    boxes[0, 2, 3] = -.04
    colors = [[.8, 0., 0.], [0., .7, 0.]]
    points = [[0., 0., .019]] * 2
    rays = [[0., 0., -1.]] * 2
    normals = [[1., 0., 0.], [0., 0., -1.]]
    answer = sample(boxes, colors, points, rays, normals)
    assert not answer[:, [0, 2]].any()
    assert 0 < answer[1, 1] < answer[0, 1]
    boxes[1, 0, 3] = .08
    moved = sample(boxes, colors, points, rays, normals)
    assert moved[0, 0] > 0 and not moved[:, 1:].any()


def test_cloth_keeps_existing_metal_falloff_and_table_bounce():
    shader = SimpleNamespace(fabric=object(), tint=torch.tensor([.7, .5, .3]))
    spec = torch.tensor([.05, .1, .2])
    reflection = torch.tensor([0., 0., -1.])
    result = StudioShader._metal(shader, None, None, reflection, spec, None, None, None, None)
    torch.testing.assert_close(result, spec * .295 + .004 * shader.tint)


def test_parallel_slabs_and_behind_intersections_keep_rays_finite_and_forward():
    box = torch.eye(4)[None]
    # Ray 0 intersects the extended line behind its origin despite a positive center dot.
    points = [[.0201, -.007, 0.], [0., 0., .005], [0., 0., .04],
              [.02, 0., .04], [.035, 0., .04]]
    rays = [[.25, .968246, 0.]] + [[0., 0., -1.]] * 4
    rgb = sample(box, [[1., 1., 1.]], points, rays, [[1., 0., 0.]] * 5)
    assert torch.isfinite(rgb).all()
    assert not rgb[:2].any() and not rgb[4].any()
    assert 0 < rgb[3, 0] < rgb[2, 0]


def test_partial_occlusion_transmits_the_uncovered_part_of_the_lobe():
    boxes = torch.eye(4)[None].repeat(2, 1, 1)
    boxes[1, 2, 3] = -.04
    boxes[1, 0, 3] = .020
    colors = [[1., 0., 0.], [0., 1., 0.]]
    points = [[x, 0., .04] for x in (.017, .020, .023)]
    rays = [[0., 0., -1.]] * 3
    normals = [[1., 0., 0.]] * 3
    rgb = sample(boxes, colors, points, rays, normals)
    assert rgb[0, 0] > rgb[1, 0] > 0 and rgb[2, 0] == 0
    assert rgb[2, 1] > rgb[1, 1] > 0 and rgb[0, 1] == 0
    torch.testing.assert_close(sample(boxes.flip(0), colors[::-1], points, rays, normals), rgb)


def test_coplanar_returns_use_mesh_order_for_exact_ties():
    boxes = torch.eye(4)[None].repeat(2, 1, 1)
    rgb = sample(boxes, [[1., 0., 0.], [0., 1., 0.]], [[0., 0., .04]],
                 [[0., 0., -1.]], [[1., 0., 0.]])
    assert rgb[0, 0] > 0 and rgb[0, 1] == 0


def test_neutral_dome_or_black_cap_keeps_vertical_axis():
    sky = np.ones((128, 256, 3), np.float32)
    np.testing.assert_allclose(_overhead_axis(sky, 6), [0, 0, 1], atol=1.e-7)
    sky[:] = 0
    sky[100, 75] = 1000
    np.testing.assert_array_equal(_overhead_axis(sky, 6), [0, 0, 1])


def test_radiance_gain_does_not_change_direction():
    sky = np.random.default_rng(1).random((128, 256, 3), dtype=np.float32)
    v = _overhead_axis(sky, 6)
    np.testing.assert_allclose(np.linalg.norm(v), 1.)
    np.testing.assert_allclose(_overhead_axis(sky * 8, 6), v)
    np.testing.assert_allclose(_overhead_axis(np.roll(sky, 64, axis=1), 6), [v[1], -v[0], v[2]])


def test_one_emitter_uses_positive_y_longitude_and_north_pole():
    sky = np.zeros((128, 256, 3), np.float32)
    sky[13, 159] = 8.
    sky[24, 60] = 1.e6
    theta, phi = np.pi * 13.5 / 128, np.pi * 31.5 / 128
    expected = [np.sin(theta) * np.sin(phi), np.sin(theta) * np.cos(phi), np.cos(theta)]
    np.testing.assert_allclose(_overhead_axis(sky, 6), expected)


def test_two_emitters_use_texel_solid_angle_and_rec709_luminance():
    sky = np.zeros((128, 256, 3), np.float32)
    sky[2, 102, 0] = 1.
    sky[17, 230, 1] = 1.
    v = np.zeros(3)
    for row, col, weight in ((2, 102, .2126), (17, 230, .7152)):
        t, p = np.pi * (row + .5) / 128, np.pi * (col + .5 - 128) / 128
        v += weight * np.sin(t) * np.array([np.sin(t) * np.sin(p), np.sin(t) * np.cos(p), np.cos(t)])
    np.testing.assert_allclose(_overhead_axis(sky, 6), v / np.linalg.norm(v))


def test_room_limits_exclude_large_floor_and_foreground():
    def part(points):
        return SimpleNamespace(vertices=np.asarray(points, dtype=float))

    meshes = {
        "room_l": part([[-2., 0., 0.], [-2., 0., 3.]]),
        "room_r": part([[2., 0., 0.], [2., 0., 3.]]),
        "room_ground": part([[-20., -20., 0.], [20., 20., 0.]]),
        "table": part([[-3., -3., 0.], [3., 3., 0.]]),
    }
    np.testing.assert_equal(_room_bounds(meshes), [-2., 2., 3.])


def test_symmetric_walls_occlude_oblique_rays_without_darkening_center():
    bounds = torch.tensor([-2., 2., 2.])
    x = torch.linspace(-.7, .7, 11)
    points = torch.stack((x, torch.zeros_like(x), torch.full_like(x, .7)), dim=1)
    rays = torch.tensor([[.8, 0., .6]]).expand_as(points)
    rough = torch.full_like(points[:, :1], .4)
    visibility = _table_wall_visibility(points, rays, rough, bounds)
    assert visibility[5, 0].item() == pytest.approx(1.)
    assert visibility[0, 0] > 1 > visibility[-1, 0] > 0
    assert (visibility[:-1] >= visibility[1:]).all()
    mirror = torch.tensor([-1., 1., 1.])
    reflected = _table_wall_visibility(points * mirror, rays * mirror, rough, bounds)
    torch.testing.assert_close(visibility, reflected)


def test_room_origin_can_move_and_degenerate_rays_stay_finite():
    bounds = torch.tensor([-2., 2., 2.])
    xyz = torch.tensor([[0., 0., 2.], [1., 0., 1.]])
    rays = torch.tensor([[1., 0., 0.], [0., 0., 1.]])
    rough = torch.tensor([[0.], [.4]])
    expected = _table_wall_visibility(xyz, rays, rough, bounds)
    assert torch.isfinite(expected).all()
    actual = _table_wall_visibility(xyz + torch.tensor([3., 0., 1.]), rays, rough,
                                    bounds + torch.tensor([3., 3., 1.]))
    torch.testing.assert_close(expected, actual)


def test_overhead_lambert_and_ggx_at_normal_incidence():
    n = torch.tensor([[0., 0., 1.]])
    nv = torch.ones((1, 1))
    f0 = torch.tensor([[.04, .10, .25]])
    rough = torch.tensor([[.4]])
    diffuse, specular = _overhead_light(n, n, nv, rough, f0)
    torch.testing.assert_close(diffuse, nv / math.pi)
    torch.testing.assert_close(specular, f0 / (4 * math.pi * rough**4))


def test_backfaces_and_exactly_tangent_receivers_receive_no_direct_flux():
    n = torch.tensor([[0., 0., -1.], [1., 0., 0.]])
    nv = torch.ones((2, 1))
    d, s = _overhead_light(n, n, nv, torch.zeros_like(nv), torch.full_like(n, .04))
    assert not d.any() and not s.any()


def test_ggx_half_vector_matches_explicit_three_dimensional_reference():
    gen = np.random.default_rng(5)
    v = gen.normal(size=(1024, 3))
    n = gen.normal(size=(1024, 3))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    nv = (v * n).sum(axis=-1, keepdims=True)
    n[nv[:, 0] < 0] *= -1
    nv = abs(nv)
    f0 = gen.uniform(.04, .8, (len(v), 3))
    rough = gen.uniform(.2, .95, (len(v), 1))
    h = v + np.array([0., 0., 1.])
    h /= np.linalg.norm(h, axis=-1, keepdims=True)
    nh = (h * n).sum(axis=-1, keepdims=True).clip(0, 1)
    nl = n[:, 2:].clip(0., 1.)
    vh = (v * h).sum(axis=-1, keepdims=True)
    d = rough**4 / (math.pi * (1 + (rough**4 - 1) * nh**2)**2)
    f = f0 + (1 - f0) * (1 - vh)**5
    g = .5 / np.maximum(1.e-6, nl * np.sqrt(nv**2 * (1 - rough**4) + rough**4)
                        + nv * np.sqrt(nl**2 * (1 - rough**4) + rough**4))
    args = [torch.as_tensor(a) for a in (n, v, nv, rough, f0)]
    diffuse, specular = _overhead_light(*args)
    np.testing.assert_allclose(diffuse, nl / math.pi)
    np.testing.assert_allclose(specular, d * f * g * nl, atol=1.e-8)


def test_zero_roughness_and_antipodal_rays_stay_finite():
    n = torch.tensor([[0., 0., 1.], [0., 1., 0.]])
    view = torch.tensor([[0., 0., 1.], [0., 0., -1.]])
    nv = torch.tensor([[1.], [0.]])
    diffuse, specular = _overhead_light(n, view, nv, torch.zeros_like(nv), torch.full_like(n, .04))
    assert torch.isfinite(diffuse).all() and torch.isfinite(specular).all()
    assert specular[0].min() > 0 and not specular[1].any()
